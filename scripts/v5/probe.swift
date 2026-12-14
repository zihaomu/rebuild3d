// CLI integration checks against real v4/v5 projects with no writes to originals.
import Foundation

@main struct Probe {
    static func main() {
        do { try run() }
        catch {
            FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
            exit(1)
        }
    }

    static func run() throws {
        let args = CommandLine.arguments
        guard args.count > 2 else { throw ProjectError.invalid("Expected command and path") }
        let folder = URL(fileURLWithPath: args[2])
        switch args[1] {
        case "inspect":
            let project = try ProjectStore.open(folder)
            print("photos", project.manifest.photos.count)
            if let model = project.modelURL { print("sha256", try PhotoInspector.contentSHA256(at: model)) }
            if let depth = project.manifest.model?.approximation?.embeddedDepth {
                print("detected", depth.detected, "used", depth.used, "area", depth.areaFraction)
            }
        case "create":
            let urls = args.dropFirst(3).map { URL(fileURLWithPath: $0) }
            var project = try ProjectStore.create(at: folder)
            let imported = try PhotoImporter.importPhotos(from: urls, into: folder)
            guard imported.issues.isEmpty, imported.photos.count >= 3 else {
                throw ProjectError.invalid(imported.summary)
            }
            project.manifest.photos = imported.photos
            try ProjectStore.save(project)
            let reopened = try ProjectStore.open(folder)
            print("Imported and reopened", reopened.manifest.photos.count)
        case "import-result":
            let project = try ProjectStore.open(folder)
            let source = URL(fileURLWithPath: args[3])
            let result = try ApproximateResultStore.importResult(from: source, into: project)
            let reopened = try ProjectStore.open(folder)
            guard let expected = result.modelURL, let actual = reopened.modelURL,
                  try PhotoInspector.contentSHA256(at: expected) == PhotoInspector.contentSHA256(at: actual),
                  let depth = reopened.manifest.model?.approximation?.embeddedDepth,
                  depth == result.manifest.model?.approximation?.embeddedDepth else {
                throw ProjectError.invalid("Result import failed")
            }
            print("Reopened", depth.used, "contributing images")
        case "export":
            let project = try ProjectStore.open(folder)
            let destination = URL(fileURLWithPath: args[3])
            try ProjectStore.exportModel(project, to: destination)
            guard let source = project.modelURL, try PhotoInspector.contentSHA256(at: source) ==
                    PhotoInspector.contentSHA256(at: destination) else { throw ProjectError.invalid("USDZ mismatch") }
            print("Exported", try PhotoInspector.contentSHA256(at: destination))
        case "bundle":
            let bundle = try ApproximateResultStore.load(folder)
            print("Validated", bundle.formatVersion, bundle.artifacts.count)
        case "save-draft":
            let draft = try ProjectStore.open(folder)
            let dest = URL(fileURLWithPath: args[3])
            let store = DraftProjectStore(root: folder.deletingLastPathComponent())
            _ = try store.saveAs(draft, to: dest)
            let reopened = try ProjectStore.open(dest)
            guard let original = draft.modelURL, let copy = reopened.modelURL,
                  try PhotoInspector.contentSHA256(at: original) == PhotoInspector.contentSHA256(at: copy) else {
                throw ProjectError.invalid("Draft transfer failed")
            }
            print("Saved and reopened", copy.path)
        default: throw ProjectError.invalid("Unknown probe")
        }
    }
}
