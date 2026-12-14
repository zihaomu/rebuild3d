import Foundation
import Rebuild3DCore

// This executable is built and shipped with the app; ordinary users never invoke Swift.
func emit(_ value: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: value, options: [.sortedKeys]) else { return }
    FileHandle.standardOutput.write(data + Data([10]))
}

do {
    let args = CommandLine.arguments
    guard args.count == 4, ["prepare", "inspect-depth"].contains(args[1]) else {
        throw ProjectError.invalid("Usage: rebuild3d-native-worker prepare|inspect-depth PHOTOS_JSON NEW_OUTPUT_DIRECTORY")
    }
    let photos = try JSONDecoder().decode([SparseSourcePhoto].self, from: Data(contentsOf: URL(fileURLWithPath: args[2])))
    if args[1] == "inspect-depth" {
        let out = URL(fileURLWithPath: args[3])
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: false)
        for photo in photos {
            try autoreleasepool {
                guard try PhotoInspector.contentSHA256(at: URL(fileURLWithPath: photo.sourcePath)) == photo.sourceSHA256
                    else { throw ProjectError.invalid("Photo changed: " + photo.name) }
                emit(try EmbeddedDepth.extract(photo, to: out))
            }
        }
    } else {
        try SparseInputPreparation.prepare(photos, at: URL(fileURLWithPath: args[3])) { done, total, name in
            emit(["protocolVersion": 1, "event": "progress", "stage": "prepare",
                  "completed": done, "total": total, "photo": name])
        }
    }
    emit(["protocolVersion": 1, "event": "completed", "stage": "prepare"])
} catch {
    emit(["protocolVersion": 1, "event": "failed", "stage": "prepare", "message": error.localizedDescription])
    exit(1)
}
