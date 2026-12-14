// Unit-level integration check of the unmodified AppModel. No UI events or window assertions.
import Foundation
import RealityKit
import Rebuild3DCore

@main struct ModelCheck {
    @MainActor static func waitForTask(_ app: AppModel) async throws {
        while app.isBusy { try await Task.sleep(for: .milliseconds(100)) }
        if let error = app.errorMessage { throw ProjectError.invalid(error) }
    }

    @MainActor static func main() async throws {
        let root = URL(fileURLWithPath: CommandLine.arguments[1])
        let projectURL = root.appendingPathComponent("B.rebuild3d")
        let model = AppModel()
        model.openProject(at: projectURL)
        try await waitForTask(model)
        guard let previous = model.project, previous.manifest.photos.count == 7, let old = previous.modelURL,
              let removed = previous.manifest.photos.first(where: { $0.originalName == "IMG_4503.HEIC" }) else {
            throw ProjectError.invalid("Expected the seven-photo test copy")
        }
        let original = try PhotoInspector.contentSHA256(at: old)
        model.selectedPhotoID = removed.id
        model.removeSelectedPhoto()
        guard model.project?.modelIsOutdated == true, model.canReconstruct, model.isDirty else {
            throw ProjectError.invalid("Outdated model flag not set")
        }
        let start = Date()
        model.reconstruct()
        try await waitForTask(model)
        let total = Date().timeIntervalSince(start)
        let status = model.status
        guard let updated = model.project, updated.manifest.photos.count == 6, !updated.modelIsOutdated,
              let depth = updated.manifest.model?.approximation?.embeddedDepth,
              depth.detected == 1, depth.photos.count == 6, !depth.photos.contains(where: { $0.photoID == removed.id }),
              let newURL = updated.modelURL, old != newURL, try PhotoInspector.contentSHA256(at: old) == original else {
            throw ProjectError.invalid("New result did not match changed inputs")
        }
        model.save()
        try await waitForTask(model)
        let fresh = AppModel()
        fresh.openProject(at: projectURL)
        try await waitForTask(fresh)
        guard let project = fresh.project, project.manifest.model?.approximation?.embeddedDepth == depth,
              !fresh.sourceLegend.isEmpty, project.modelURL == newURL else {
            throw ProjectError.invalid("Missing provenance on reopen")
        }
        var views: [[String: String]] = []
        var paths = Set<String>()
        for appearance in ModelAppearance.allCases {
            fresh.appearance = appearance
            guard let asset = fresh.displayedModelURL else { throw ProjectError.invalid("No asset") }
            let entity = try await Entity(contentsOf: asset)
            let bounds = entity.visualBounds(relativeTo: nil)
            guard bounds.boundingRadius.isFinite, bounds.boundingRadius > 0 else {
                throw ProjectError.invalid("Empty display asset")
            }
            paths.insert(asset.path)
            views.append(["name": appearance.rawValue, "description": fresh.sourceDescription,
                          "sha256": try PhotoInspector.contentSHA256(at: asset)])
        }
        guard paths.count == 3 else { throw ProjectError.invalid("Missing view") }
        let destination = root.appendingPathComponent("换图 验收.usdz")
        try ProjectStore.exportModel(project, to: destination)
        let companion = root.appendingPathComponent("换图 验收.rebuild3d-result")
        let exported = try ApproximateResultStore.load(companion)
        guard exported.embeddedDepth == depth, try PhotoInspector.contentSHA256(at: destination) ==
                PhotoInspector.contentSHA256(at: newURL) else { throw ProjectError.invalid("Export mismatch") }
        let report: [String: Any] = ["scope": "AppModel in a test executable, no window or UI events",
            "generationSeconds": total, "status": status, "reopenedStatus": fresh.status, "photos": 6,
            "detected": depth.detected, "used": depth.used, "area": depth.areaFraction,
            "previousModel": original, "views": views, "legendCount": fresh.sourceLegend.count,
            "exportedArtifacts": exported.artifacts.count]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
            .write(to: root.appendingPathComponent("verified.json"), options: .atomic)
    }
}
