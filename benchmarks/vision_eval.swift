import Foundation
import Vision
import AppKit

// CLI: vision_eval <mode: face|ocr> <image_path>
// Outputs JSON to stdout.
guard CommandLine.arguments.count >= 3 else {
    fputs("Usage: vision_eval <face|ocr> <image_path>\n", stderr)
    exit(1)
}
let mode = CommandLine.arguments[1]
let path = CommandLine.arguments[2]
guard let nsImage = NSImage(contentsOfFile: path),
      let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fputs("Failed to load image: \(path)\n", stderr)
    exit(2)
}

let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
let width = Double(cgImage.width)
let height = Double(cgImage.height)

if mode == "face" {
    let req = VNDetectFaceRectanglesRequest()
    try handler.perform([req])
    var boxes: [[String: Double]] = []
    for obs in req.results ?? [] {
        let bb = obs.boundingBox
        // Vision uses bottom-left origin; convert to top-left pixel coords [x1, y1, x2, y2]
        let x1 = bb.origin.x * width
        let y1 = (1.0 - bb.origin.y - bb.size.height) * height
        let x2 = (bb.origin.x + bb.size.width) * width
        let y2 = (1.0 - bb.origin.y) * height
        boxes.append(["x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": Double(obs.confidence)])
    }
    let out: [String: Any] = ["width": width, "height": height, "faces": boxes]
    let data = try JSONSerialization.data(withJSONObject: out)
    print(String(data: data, encoding: .utf8)!)
} else if mode == "ocr" {
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.usesLanguageCorrection = false
    try handler.perform([req])
    var texts: [[String: Any]] = []
    for obs in req.results ?? [] {
        if let top = obs.topCandidates(1).first {
            texts.append(["text": top.string, "conf": Double(top.confidence)])
        }
    }
    let out: [String: Any] = ["texts": texts]
    let data = try JSONSerialization.data(withJSONObject: out)
    print(String(data: data, encoding: .utf8)!)
} else {
    fputs("Unknown mode: \(mode)\n", stderr)
    exit(1)
}
