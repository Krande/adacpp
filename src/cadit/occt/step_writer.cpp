#include <cctype>
#include <iostream>
#include <memory>
#include <filesystem>
#include <string>

#include "static_param_guard.h"
#include "../../occt_compat.h"

#include <stdexcept>

#include <APIHeaderSection_MakeHeader.hxx>
#include <BRepBuilderAPI_Transform.hxx>
#include <BRep_Builder.hxx>
#include <DESTEP_Parameters.hxx>
#include <OSD_FileSystem.hxx>
#include <StepData_Protocol.hxx>
#include <StepData_StepModel.hxx>
#include <StepData_StepWriter.hxx>
#include <Interface_Check.hxx>
#include <Interface_CheckIterator.hxx>
#include <TCollection_HAsciiString.hxx>
#include <TopLoc_Location.hxx>
#include <UnitsMethods_LengthUnit.hxx>
#include <gp_Trsf.hxx>
#include <BinXCAFDrivers.hxx>
#include <Standard_Failure.hxx>
#include <Interface_Static.hxx>
#include <STEPCAFControl_Writer.hxx>
#include <TCollection_ExtendedString.hxx>
#include <TDocStd_Application.hxx>
#include <TDocStd_Document.hxx>
#include <TopoDS_Compound.hxx>
#include <XCAFDoc_DocumentTool.hxx>
#include <XSControl_WorkSession.hxx>
#include <TDF_Label.hxx>
#include <XCAFDoc_ColorTool.hxx>
#include <XCAFDoc_ShapeTool.hxx>
#include "../../helpers/helpers.h"
#include "step_writer.h"

namespace {

// The code point at s[i], moving i past it. A byte that starts no well-formed UTF-8 sequence is taken
// as Latin-1. (OCCT's own decoder doesn't check, and reads past the end of a truncated sequence.)
char32_t next_code_point(const std::string &s, std::size_t &i) {
    const auto lead = static_cast<unsigned char>(s[i++]);
    const std::size_t extra = lead < 0xC0 || lead >= 0xF8 ? 0 : lead < 0xE0 ? 1 : lead < 0xF0 ? 2 : 3;
    if (extra == 0 || i + extra > s.size())
        return lead;
    char32_t cp = lead & (0x3F >> extra);
    for (std::size_t k = 0; k < extra; ++k) {
        const auto c = static_cast<unsigned char>(s[i + k]);
        if ((c & 0xC0) != 0x80)
            return lead;
        cp = (cp << 6) | (c & 0x3F);
    }
    constexpr char32_t smallest[] = {0, 0x80, 0x800, 0x10000};
    if (cp < smallest[extra] || cp > 0x10FFFF || (cp >= 0xD800 && cp < 0xE000))
        return lead;
    i += extra;
    return cp;
}

bool is_plain(char c) {
    return c >= 0x20 && c < 0x7F;
}

// Whether StepData_StepWriter::CleanTextForSend would take the backslash at s[i] for the start of a
// control directive (\X2\, \X41\, \S\, \PA\ ...) and leave it as it is instead of doubling it.
bool looks_like_directive(const std::string &s, std::size_t i) {
    const auto at = [&](std::size_t k) { return i + k < s.size() ? s[i + k] : ' '; };
    // What step_string encodes starts with a backslash too.
    const auto slash = [&](std::size_t k) { return at(k) == '\\' || !is_plain(at(k)); };
    const auto hex = [&](std::size_t k) { return std::isxdigit(static_cast<unsigned char>(at(k))) != 0; };
    const char kind = at(1);
    if (kind == 'X')
        return ((at(2) == '0' || at(2) == '2' || at(2) == '4') && slash(3)) || (hex(2) && hex(3) && slash(4));
    if (kind == 'P')
        return std::isalpha(static_cast<unsigned char>(at(2))) != 0 && slash(3);
    return (kind == 'S' || kind == 'N' || kind == 'T') && slash(2);
}

// UTF-8 text as the ASCII to hand to OCCT for a STEP string. OCCT writes the bytes above ASCII as they
// are, which ISO 10303-21 doesn't allow, but keeps control directives: so everything outside printable
// ASCII becomes \X2\ (or \X4\ above the basic plane) here. Quotes and backslashes stay, OCCT doubles them.
// Neighbours share a directive, up to 8 of them: write_model doesn't break a line inside one.
std::string step_string(const std::string &utf8) {
    std::string out;
    out.reserve(utf8.size());
    std::size_t digits = 0, count = 0; // hex digits per character in the open directive (0: none), characters in it
    const auto set_directive = [&](std::size_t wanted) {
        if (wanted == digits && count < 8)
            return;
        if (digits != 0)
            out += "\\X0\\";
        if (wanted != 0)
            out += wanted == 8 ? "\\X4\\" : "\\X2\\";
        digits = wanted;
        count = 0;
    };
    for (std::size_t i = 0; i < utf8.size();) {
        const std::size_t start = i;
        const char32_t cp = next_code_point(utf8, i);
        if (is_plain(utf8[start]) && !(cp == '\\' && looks_like_directive(utf8, start))) {
            set_directive(0);
            out += utf8[start];
            continue;
        }
        set_directive(cp > 0xFFFF ? 8 : 4);
        for (std::size_t k = digits; k-- > 0;)
            out += "0123456789ABCDEF"[(cp >> (4 * k)) & 0xF];
        ++count;
    }
    set_directive(0);
    return out;
}

// STEPCAFControl_Writer::Write, but with sound line breaks in strings. OCCT breaks a long string after a
// space, else after a backslash, else anywhere, so also inside a '' or \\ or \X2\...\X0\. Its reader then
// doesn't recognise them. Here such a break moves to the end of what it would have cut in two.
bool write_model(STEPCAFControl_Writer &writer, const std::string &filename) {
    const Handle(StepData_StepModel) model = writer.ChangeWriter().Model();
    APIHeaderSection_MakeHeader().Apply(model);
    StepData_StepWriter lines(model);
    lines.SendModel(Handle(StepData_Protocol)::DownCast(model->Protocol()));
    const std::shared_ptr<std::ostream> file = OSD_FileSystem::DefaultFileSystem()->OpenOStream(
        filename.c_str(), std::ios::out | std::ios::binary | std::ios::trunc);
    if (!file || lines.CheckList().CCheck(0)->HasFailed())
        return false;

    std::string out;
    std::string token; // the '' or \\ or directive begun but not complete, empty between them
    bool in_string = false, break_due = false;
    for (int i = 1; i <= lines.NbLines(); ++i) {
        out.clear();
        const std::string line = lines.Line(i)->ToCString();
        for (const char c : line) {
            if (break_due && token.empty()) {
                out += '\n';
                break_due = false;
            }
            out += c;
            if (!token.empty()) {
                token += c;
                if (token == "''" || token == "\\\\" || token.ends_with("\\X0\\"))
                    token.clear();
            } else if (c == '\'') {
                in_string = !in_string;
            } else if (in_string && c == '\\') {
                token = c;
            }
        }
        // A quote on both sides of a break is a '' cut in two: a string that ends has a , or ) after it.
        if (token.empty() && !in_string && line.ends_with('\'') && i < lines.NbLines() &&
            *lines.Line(i + 1)->ToCString() == '\'') {
            token = '\'';
            in_string = true;
        }
        break_due = !token.empty();
        if (!break_due)
            out += '\n';
        *file << out;
    }
    file->flush();
    return file->good();
}

} // namespace

void ensure_step_params_registered() {
    // The writer with names and colours: it registers its own parameters and those of the plain reader and writer.
    static const bool registered = [] {
        const STEPCAFControl_Writer writer;
        return true;
    }();
    (void) registered;
}

class AdaCPPStepWriter {
public:
    explicit AdaCPPStepWriter(const std::string &top_level_name = "Assembly") {
        app_ = new TDocStd_Application();
        // Register the binary XCAF storage driver and create the in-memory doc
        // with the "BinXCAF" format. OCCT is built with OCCT_NO_PLUGINS (no
        // resource-file driver loading), so a format whose driver isn't
        // explicitly registered (the previous "XmlOcaf" — the XML driver/TKXml*
        // isn't even linked for wasm) throws when the document is created/used,
        // which terminates the wasm module. BinXCAFDrivers::DefineFormat
        // registers the (linked) binary driver so the doc is valid.
        BinXCAFDrivers::DefineFormat(app_);
        doc_ = new TDocStd_Document(TCollection_ExtendedString("BinXCAF"));
        app_->InitDocument(doc_);

        // The shape tool
        shape_tool_ = XCAFDoc_DocumentTool::ShapeTool(doc_->Main());
        // Set auto naming to false
        shape_tool_->SetAutoNaming(false);

        // The color tool
        color_tool_ = XCAFDoc_DocumentTool::ColorTool(doc_->Main());

        // Set up the compound
        comp_builder_.MakeCompound(comp_);

        tll_ = shape_tool_->AddShape(comp_, Standard_True);
        set_name(tll_, step_string(top_level_name));
    }

    void add_shape(const TopoDS_Shape &shape, const std::string &name, const Color &rgb_color,
                   const TDF_Label &parent = TDF_Label()) {
        comp_builder_.Add(comp_, shape);
        TDF_Label parent_label = parent.IsNull() ? tll_ : parent;
        TDF_Label shape_label = shape_tool_->AddSubShape(parent_label, shape);
        if (shape_label.IsNull()) {
            shape_label = shape_tool_->AddShape(shape, Standard_False, Standard_False);
            //            std::cout << "Adding as SubShape label generated an IsNull label. Adding as shape instead" <<
            //            std::endl;
        }
        set_color(shape_label, rgb_color, color_tool_);
        set_name(shape_label, step_string(name));
    }

    void add_shape_handle(const TopoDS_Shape &shape, const std::string &name, const Color &rgb_color) {
        add_shape(shape, name, rgb_color);
    }

    void export_step(const std::filesystem::path &step_file, const std::string &unit = "m",
                     const std::string &schema = "AP214") const {
        // Create the directory if it doesn't exist and check that step_file.parent_path() is not ""

        if (!step_file.parent_path().empty() && step_file.parent_path() != "") {
            std::filesystem::create_directories(step_file.parent_path());
        }

        // Set up the writer
        Handle(XSControl_WorkSession) session = new XSControl_WorkSession();

        STEPCAFControl_Writer writer(session, Standard_False);
        writer.SetColorMode(Standard_True);
        writer.SetNameMode(Standard_True);

        // Interface_Static is process-global; restore these on scope exit so a
        // STEP write doesn't leak its unit/schema into later OCC operations.
        const InterfaceStaticCValGuard cascade_guard("xstep.cascade.unit");
        const InterfaceStaticCValGuard unit_guard("write.step.unit");
        const InterfaceStaticCValGuard schema_guard("write.step.schema");
        // OCC's write.step.unit only recognizes UPPERCASE units ("M", "MM", "INCH", ...); an
        // unrecognized value (e.g. adapy's Units.M.value "m") silently falls back to MILLIMETRE,
        // which then declares MILLI while the coordinates stay metre-valued — a malformed,
        // 1000x-off round-trip. Uppercase so "m" -> "M" (parity with the pythonocc backend writer).
        std::string unit_uc = unit;
        for (char &c : unit_uc)
            c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        // ``xstep.cascade.unit`` tells OCC what unit the IN-MEMORY model is in; ``write.step.unit``
        // what the file declares (OCC converts between them). The cascade unit is a process-global
        // that defaults to MM. adapy models are in ``unit`` (metres) — without pinning the cascade
        // unit to match, OCC treats the metre coords as MM and writes every coordinate 1000x off
        // (3.0 m -> "0.003"). Set both equal so no conversion happens (parity with the pythonocc
        // backend writer, src/ada/occ/step/writer.py).
        Interface_Static::SetCVal("xstep.cascade.unit", unit_uc.c_str());
        Interface_Static::SetCVal("write.step.unit", unit_uc.c_str());
        Interface_Static::SetCVal("write.step.schema", schema.c_str());

        writer.Transfer(doc_, STEPControl_AsIs);
        if (!write_model(writer, step_file.string())) {
            throw std::runtime_error("STEP export failed");
        }
    }

private:
    Handle(TDocStd_Application) app_;
    Handle(TDocStd_Document) doc_;
    Handle(XCAFDoc_ShapeTool) shape_tool_;
    Handle(XCAFDoc_ColorTool) color_tool_;
    TopoDS_Compound comp_;
    BRep_Builder comp_builder_;
    TDF_Label tll_;
};

// take in a list of box dimensions and origins and write to step file using the AdaCPPStepWriter class
void write_boxes_to_step(const std::string &filename, const std::vector<std::vector<float>> &box_origins,
                         const std::vector<std::vector<float>> &box_dims) {
    check_box_arguments(box_origins, box_dims);
    AdaCPPStepWriter writer(filename);
    for (int i = 0; i < box_origins.size(); i++) {
        TopoDS_Solid box = create_box(box_origins[i], box_dims[i]);
        Color color = random_color();
        writer.add_shape(box, "box_" + std::to_string(i), color);
    }
    writer.export_step(filename);
}

// Write arbitrary shapes (each with a name + color) to a STEP file with OCAF
// names/colors. Backs adapy's StepWriter under the adacpp CAD backend.
void write_shapes_to_step(const std::string &filename, const std::vector<TopoDS_Shape> &shapes,
                          const std::vector<std::string> &names, const std::vector<Color> &colors,
                          const std::string &unit, const std::string &schema, const std::string &top_level_name) {
    // Translate OCCT failures into a std::runtime_error so nanobind reports a
    // Python exception instead of the module aborting (an uncaught Standard_Failure
    // under wasm-EH calls std::terminate).
    try {
        AdaCPPStepWriter writer(top_level_name);
        for (std::size_t i = 0; i < shapes.size(); ++i) {
            if (shapes[i].IsNull())
                continue;
            const std::string name = i < names.size() ? names[i] : ("shape_" + std::to_string(i));
            const Color color = i < colors.size() ? colors[i] : Color();
            writer.add_shape_handle(shapes[i], name, color);
        }
        writer.export_step(filename, unit, schema);
    } catch (const Standard_Failure &e) {
        throw std::runtime_error(std::string("OCCT STEP write failed: ") + occt_failure_type(e) + ": " +
                                 occt_failure_message(e));
    }
}

void write_named_solids_to_step(const std::string &filename, const std::vector<TopoDS_Shape> &shapes,
                                const std::vector<std::string> &names, const std::vector<Color> &colors,
                                const std::string &unit, const std::string &file_name,
                                const std::string &file_description, const std::string &author,
                                const std::string &organization, const std::string &assembly_name,
                                const std::string &schema) {
    if (names.size() != shapes.size())
        throw std::invalid_argument("write_step_solids: names must have one entry per shape");
    if (!colors.empty() && colors.size() != shapes.size())
        throw std::invalid_argument("write_step_solids: colors must be empty or have one entry per shape");
    auto upper = [](std::string s) {
        for (char &c : s)
            c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        return s;
    };
    // The in-memory model is in metres. The file declares `unit`; for MM the geometry itself is
    // scaled so that the numbers written match the declared unit, with the OCCT cascade unit,
    // the document unit and the file unit all equal (no conversion left to OCCT's statics).
    const std::string u = upper(unit);
    double scale = 1.0;
    UnitsMethods_LengthUnit doc_unit = UnitsMethods_LengthUnit_Meter;
    if (u == "MM" || u == "MILLIMETRE" || u == "MILLIMETER") {
        scale = 1000.0;
        doc_unit = UnitsMethods_LengthUnit_Millimeter;
    } else if (!(u == "M" || u == "METRE" || u == "METER")) {
        throw std::invalid_argument("write_step_solids: unit must be 'm' or 'mm', got '" + unit + "'");
    }
    const std::string s = upper(schema);
    DESTEP_Parameters::WriteMode_StepSchema schema_enum;
    if (s == "AP214" || s == "AP214IS")
        schema_enum = DESTEP_Parameters::WriteMode_StepSchema_AP214IS;
    else if (s == "AP203")
        schema_enum = DESTEP_Parameters::WriteMode_StepSchema_AP203;
    else if (s == "AP242" || s == "AP242DIS")
        schema_enum = DESTEP_Parameters::WriteMode_StepSchema_AP242DIS;
    else
        throw std::invalid_argument("write_step_solids: schema must be AP214, AP203 or AP242, got '" + schema + "'");

    try {
        Handle(TDocStd_Application) app = new TDocStd_Application();
        BinXCAFDrivers::DefineFormat(app); // see AdaCPPStepWriter: the only linked storage driver
        Handle(TDocStd_Document) doc = new TDocStd_Document(TCollection_ExtendedString("BinXCAF"));
        app->InitDocument(doc);
        XCAFDoc_DocumentTool::SetLengthUnit(doc, 1.0, doc_unit);
        Handle(XCAFDoc_ShapeTool) st = XCAFDoc_DocumentTool::ShapeTool(doc->Main());
        Handle(XCAFDoc_ColorTool) ct = XCAFDoc_DocumentTool::ColorTool(doc->Main());
        st->SetAutoNaming(false);

        gp_Trsf trsf;
        if (scale != 1.0)
            trsf.SetScale(gp_Pnt(0.0, 0.0, 0.0), scale);
        TDF_Label root;
        if (!assembly_name.empty()) {
            root = st->NewShape();
            set_name(root, step_string(assembly_name));
        }
        for (std::size_t i = 0; i < shapes.size(); ++i) {
            if (shapes[i].IsNull())
                throw std::invalid_argument("write_step_solids: shape " + std::to_string(i) + " is null");
            const TopoDS_Shape sh =
                scale == 1.0 ? shapes[i] : BRepBuilderAPI_Transform(shapes[i], trsf, Standard_True).Shape();
            const TDF_Label lab = st->AddShape(sh, Standard_False, Standard_False);
            set_name(lab, step_string(names[i]));
            if (!colors.empty())
                set_color(lab, colors[i], ct);
            if (!root.IsNull())
                st->AddComponent(root, lab, TopLoc_Location());
        }
        if (!root.IsNull())
            st->UpdateAssemblies();

        // Explicit parameters rather than the process-global Interface_Static values: the file
        // unit equals the document unit, so OCCT writes the numbers as they are.
        ensure_step_params_registered(); // or the first file of a process is written with all switches at 0
        DESTEP_Parameters params;
        params.InitFromStatic();
        params.WriteUnit = doc_unit;
        params.WriteSchema = schema_enum;

        Handle(XSControl_WorkSession) session = new XSControl_WorkSession();
        STEPCAFControl_Writer writer(session, Standard_False);
        writer.SetColorMode(colors.empty() ? Standard_False : Standard_True);
        writer.SetNameMode(Standard_True);
        if (!writer.Transfer(doc, params, STEPControl_AsIs))
            throw std::runtime_error("write_step_solids: transfer to the STEP model failed");

        const std::filesystem::path out(filename);
        if (!out.parent_path().empty())
            std::filesystem::create_directories(out.parent_path());
        APIHeaderSection_MakeHeader header(writer.ChangeWriter().Model());
        const std::string fname = file_name.empty() ? out.filename().string() : file_name;
        header.SetName(new TCollection_HAsciiString(step_string(fname).c_str()));
        header.SetDescriptionValue(1, new TCollection_HAsciiString(step_string(file_description).c_str()));
        header.SetAuthorValue(1, new TCollection_HAsciiString(step_string(author).c_str()));
        header.SetOrganizationValue(1, new TCollection_HAsciiString(step_string(organization).c_str()));
        header.SetOriginatingSystem(new TCollection_HAsciiString("adacpp"));

        if (!write_model(writer, filename))
            throw std::runtime_error("write_step_solids: writing '" + filename + "' failed");
    } catch (const Standard_Failure &e) {
        throw std::runtime_error(std::string("OCCT STEP write failed: ") + occt_failure_type(e) + ": " +
                                 occt_failure_message(e));
    }
}

// take in a single box dimension and origin and write to step file using the STEPControl_Writer class
void write_box_to_step(const std::string &filename, const std::vector<float> &box_origin,
                       const std::vector<float> &box_dims) {
    check_box_arguments(box_origin, box_dims);
    const TopoDS_Solid aBox = create_box(box_origin, box_dims);
    const InterfaceStaticCValGuard cascade_guard("xstep.cascade.unit", "MM"); // the box is in millimetres
    STEPControl_Writer writer;
    writer.Transfer(aBox, STEPControl_AsIs);
    writer.Write(filename.c_str());
}

std::string step_writer_to_string(STEPCAFControl_Writer &writer) {
    std::ostringstream stream;
    writer.WriteStream(stream); // Write to the string stream
    return stream.str();        // Convert the stream to a string and return it
}
