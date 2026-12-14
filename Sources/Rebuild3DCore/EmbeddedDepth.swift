import AVFoundation
import CryptoKit
import Foundation
import ImageIO

/// The map stays in the encoded image frame. No EXIF rotation here or physical units inferred.
public enum EmbeddedDepth {
    public static let version = "avdepth-1"

    public static func extract(_ photo: SparseSourcePhoto, to output: URL) throws -> [String: Any] {
        let url = URL(fileURLWithPath: photo.sourcePath)
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              CGImageSourceGetCount(source) > 0 else { throw ProjectError.invalid("Cannot read " + photo.name) }
        let index = CGImageSourceGetPrimaryImageIndex(source)
        guard let p = CGImageSourceCopyPropertiesAtIndex(source, index, nil) as? [CFString: Any] else {
            throw ProjectError.invalid("Missing photo properties: " + photo.name)
        }
        let candidates = [("disparity", kCGImageAuxiliaryDataTypeDisparity), ("depth", kCGImageAuxiliaryDataTypeDepth)]
        let found = candidates.compactMap { name, type -> (String, [AnyHashable: Any])? in
            guard let info = CGImageSourceCopyAuxiliaryDataInfoAtIndex(source, index, type) else { return nil }
            return (name, info as NSDictionary as! [AnyHashable: Any])
        }
        var record: [String: Any] = [
            "version": version, "api": "ImageIO+AVFoundation/AVDepthData",
            "os": ProcessInfo.processInfo.operatingSystemVersionString,
            "photoID": photo.id.uuidString, "sourceSHA256": photo.sourceSHA256, "primaryIndex": index,
            "width": p[kCGImagePropertyPixelWidth] ?? 0, "height": p[kCGImagePropertyPixelHeight] ?? 0,
            "orientation": p[kCGImagePropertyOrientation] ?? 1, "found": found.map { $0.0 },
            "accuracy": "unknown", "quality": "unknown", "filtered": NSNull(), "calibration": NSNull(),
            "status": found.isEmpty ? "absent" : "unreadable", "reason": found.isEmpty ? "noPayload" : "invalidPayload"
        ]
        // Pick the first decodable representation, disparity before depth. Never count the pair twice.
        for (name, info) in found {
            guard let depth = try? AVDepthData(fromDictionaryRepresentation: info) else { continue }
            let raw = depth.depthDataMap
            let w = CVPixelBufferGetWidth(raw), h = CVPixelBufferGetHeight(raw)
            let format = depth.depthDataType
            let half: Bool, kind: String
            switch format {
            case kCVPixelFormatType_DisparityFloat16: (half, kind) = (true, "disparity")
            case kCVPixelFormatType_DisparityFloat32: (half, kind) = (false, "disparity")
            case kCVPixelFormatType_DepthFloat16: (half, kind) = (true, "depth")
            case kCVPixelFormatType_DepthFloat32: (half, kind) = (false, "depth")
            default: continue
            }
            guard kind == name, w > 0, h > 0, w <= 8192, h <= 8192, w * h <= 16_777_216,
                  CVPixelBufferLockBaseAddress(raw, .readOnly) == kCVReturnSuccess else { continue }
            defer { CVPixelBufferUnlockBaseAddress(raw, .readOnly) }
            let stride = CVPixelBufferGetBytesPerRow(raw)
            guard let base = CVPixelBufferGetBaseAddress(raw), stride >= w * (half ? 2 : 4) else { continue }
            var values = [Float](), valid = Data()
            values.reserveCapacity(w * h)
            valid.reserveCapacity(w * h)
            for y in 0..<h {
                let row = base.advanced(by: stride * y)
                for x in 0..<w {
                    let value = half ? Float(row.load(fromByteOffset: 2 * x, as: Float16.self))
                                     : row.load(fromByteOffset: 4 * x, as: Float.self)
                    values.append(value)
                    valid.append(value.isFinite && value > 0 ? 1 : 0)
                }
            }
            let stem = "auxiliary/" + photo.id.uuidString
            try FileManager.default.createDirectory(at: output.appendingPathComponent("auxiliary"), withIntermediateDirectories: true)
            func store(_ data: Data, _ suffix: String) throws -> [String: String] {
                let path = stem + suffix
                try data.write(to: output.appendingPathComponent(path), options: .atomic)
                return ["path": path, "sha256": SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()]
            }
            record["map"] = try store(values.withUnsafeBytes { Data($0) }, ".f32le")
            record["valid"] = try store(valid, ".u8")
            record["kind"] = kind
            record["format"] = format
            record["size"] = [w, h]
            record["accuracy"] = depth.depthDataAccuracy == .relative ? "relative" :
                (depth.depthDataAccuracy == .absolute ? "absolute" : "unknown")
            record["quality"] = depth.depthDataQuality == .high ? "high" :
                (depth.depthDataQuality == .low ? "low" : "unknown")
            record["filtered"] = depth.isDepthDataFiltered
            if let c = depth.cameraCalibrationData {
                let size = c.intrinsicMatrixReferenceDimensions, center = c.lensDistortionCenter
                let intr = c.intrinsicMatrix, ext = c.extrinsicMatrix
                func table(_ data: Data?) -> Any {
                    guard let data, !data.isEmpty, data.count % 4 == 0, data.count <= 65536 else { return NSNull() }
                    return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                }
                let calibration: [String: Any] = [
                    "referenceSize": [size.width, size.height],
                    "K": (0..<3).map { r in (0..<3).map { intr[$0][r] } },
                    "extrinsic": (0..<3).map { r in (0..<4).map { ext[$0][r] } },
                    "convention": "AVCameraCalibrationData row-major 3x4, device calibration in mm, not world pose",
                    "pixelSizeMM": c.pixelSize, "center": [center.x, center.y],
                    "lens": table(c.lensDistortionLookupTable), "inverseLens": table(c.inverseLensDistortionLookupTable)
                ]
                if JSONSerialization.isValidJSONObject(calibration) {
                    let bytes = try JSONSerialization.data(withJSONObject: calibration, options: [.sortedKeys])
                    record["calibration"] = calibration
                    record["calibrationSHA256"] = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
                }
            }
            record["status"] = "readable"
            record["reason"] = "pendingRegistration"
            break
        }
        return record
    }
}
