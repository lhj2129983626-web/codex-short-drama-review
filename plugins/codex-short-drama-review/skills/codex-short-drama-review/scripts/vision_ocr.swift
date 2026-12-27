import Foundation
import Vision
import ImageIO

// 通用 macOS Vision 原生 OCR 工具
// 用法:
//   vision_ocr <manifest.json | image_dir> <output.json> [langs_csv] [max_concurrency]
// 说明:
//   - 若第1参数为 JSON 文件，格式为 [{"file": "/abs/path.jpg", "time": 0.5, "tag": "optional"}, ...]
//   - 若第1参数为目录，自动扫描其中 .jpg/.jpeg/.png 文件
//   - 使用 autoreleasepool 严格控制内存，避免批量处理时内存攀升

let args = CommandLine.arguments
guard args.count >= 3 else {
    fputs("Usage: vision_ocr <manifest.json|image_dir> <output.json> [langs_csv] [max_concurrency]\n", stderr)
    exit(1)
}

let inputPath = args[1]
let outputPath = args[2]
let langs: [String] = args.count >= 4 && !args[3].isEmpty
    ? args[3].split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) }
    : ["en-US", "es-ES", "pt-BR", "zh-Hans"]
let maxConcurrency = args.count >= 5 ? max(1, min(8, Int(args[4]) ?? 4)) : 4

struct InputItem {
    let file: String
    let time: Double
    let tag: String
}

let fm = FileManager.default
var isDir: ObjCBool = false
guard fm.fileExists(atPath: inputPath, isDirectory: &isDir) else {
    fputs("Input not found: \(inputPath)\n", stderr)
    exit(1)
}

var items: [InputItem] = []

if isDir.boolValue {
    let dirURL = URL(fileURLWithPath: inputPath)
    let exts = Set(["jpg", "jpeg", "png"])
    let files = ((try? fm.contentsOfDirectory(at: dirURL, includingPropertiesForKeys: nil)) ?? [])
        .filter { exts.contains($0.pathExtension.lowercased()) }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
    let regex = try? NSRegularExpression(pattern: #"(\d+(?:\.\d+)?)s\."#)
    for (idx, url) in files.enumerated() {
        var t = Double(idx) * 0.5
        let name = url.lastPathComponent
        if let m = regex?.firstMatch(in: name, range: NSRange(name.startIndex..., in: name)),
           let r = Range(m.range(at: 1), in: name),
           let parsed = Double(name[r]) {
            t = parsed
        }
        items.append(InputItem(file: url.path, time: t, tag: ""))
    }
} else {
    guard let data = try? Data(contentsOf: URL(fileURLWithPath: inputPath)),
          let raw = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
        fputs("Failed to parse JSON manifest: \(inputPath)\n", stderr)
        exit(1)
    }
    for entry in raw {
        guard let file = entry["file"] as? String else { continue }
        let t = (entry["time"] as? Double) ?? Double(entry["time"] as? Int ?? 0)
        let tag = (entry["tag"] as? String) ?? ""
        items.append(InputItem(file: file, time: t, tag: tag))
    }
}

var results = Array<[String: Any]?>(repeating: nil, count: items.count)
let lock = NSLock()
let semaphore = DispatchSemaphore(value: maxConcurrency)
let group = DispatchGroup()
let queue = DispatchQueue(label: "vision.ocr.worker", attributes: .concurrent)

for (idx, item) in items.enumerated() {
    semaphore.wait()
    group.enter()
    queue.async {
        defer {
            semaphore.signal()
            group.leave()
        }
        autoreleasepool {
            let fileURL = URL(fileURLWithPath: item.file)
            guard let source = CGImageSourceCreateWithURL(fileURL as CFURL, nil),
                  let cgImg = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
                lock.lock()
                results[idx] = [
                    "file": fileURL.lastPathComponent,
                    "path": item.file,
                    "time": item.time,
                    "tag": item.tag,
                    "lines": []
                ]
                lock.unlock()
                return
            }

            let req = VNRecognizeTextRequest()
            req.recognitionLevel = .accurate
            req.recognitionLanguages = langs
            req.usesLanguageCorrection = false

            let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
            try? handler.perform([req])

            var obsList: [[String: Any]] = []
            for obs in req.results ?? [] {
                guard let top = obs.topCandidates(1).first else { continue }
                let text = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
                if text.isEmpty { continue }
                let bb = obs.boundingBox
                // Vision 原点在左下角，统一转为左上角归一化坐标 [x1, y1, x2, y2]
                let x1 = max(0.0, min(1.0, Double(bb.minX)))
                let y1 = max(0.0, min(1.0, Double(1.0 - bb.maxY)))
                let x2 = max(0.0, min(1.0, Double(bb.maxX)))
                let y2 = max(0.0, min(1.0, Double(1.0 - bb.minY)))
                obsList.append([
                    "text": text,
                    "confidence": round(Double(top.confidence) * 1000) / 1000,
                    "box": [
                        round(x1 * 10000) / 10000,
                        round(y1 * 10000) / 10000,
                        round(x2 * 10000) / 10000,
                        round(y2 * 10000) / 10000
                    ]
                ])
            }

            lock.lock()
            results[idx] = [
                "file": fileURL.lastPathComponent,
                "path": item.file,
                "time": round(item.time * 1000) / 1000,
                "tag": item.tag,
                "lines": obsList
            ]
            lock.unlock()
        }
    }
}

group.wait()

let finalResults = results.compactMap { $0 }
let outURL = URL(fileURLWithPath: outputPath)
try? fm.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
guard let jsonData = try? JSONSerialization.data(withJSONObject: finalResults, options: []) else {
    fputs("Failed to serialize OCR results\n", stderr)
    exit(1)
}
do {
    try jsonData.write(to: outURL)
} catch {
    fputs("Failed to write output JSON: \(error)\n", stderr)
    exit(1)
}
print("OCR_OK count=\(finalResults.count)")
