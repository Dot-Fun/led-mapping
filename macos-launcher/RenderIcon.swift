import AppKit
import CoreGraphics
import Foundation
import WebKit

// Rasterizes macos-launcher/AppIcon.svg via native macOS WebKit at 1024x1024 with transparency,
// then downsamples cleanly to every required macOS .iconset size.
guard CommandLine.arguments.count >= 2 else {
    fputs("Usage: swift RenderIcon.swift <output.iconset> [path/to/AppIcon.svg]\n", stderr)
    exit(2)
}

let outDir = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let scriptDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let svgURL = CommandLine.arguments.count >= 3
    ? URL(fileURLWithPath: CommandLine.arguments[2])
    : scriptDir.appendingPathComponent("AppIcon.svg")

guard let svgText = try? String(contentsOf: svgURL, encoding: .utf8) else {
    fputs("Could not read SVG at \(svgURL.path)\n", stderr)
    exit(1)
}
try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

func resizeImage(_ cgImage: CGImage, to size: Int) -> Data? {
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    guard let ctx = CGContext(
        data: nil,
        width: size,
        height: size,
        bitsPerComponent: 8,
        bytesPerRow: 0,
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else { return nil }
    ctx.interpolationQuality = .high
    ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: size, height: size))
    guard let outCG = ctx.makeImage() else { return nil }
    let rep = NSBitmapImageRep(cgImage: outCG)
    return rep.representation(using: .png, properties: [:])
}

final class SVGRenderer: NSObject, WKNavigationDelegate {
    let webView: WKWebView
    let outDir: URL

    init(outDir: URL) {
        self.outDir = outDir
        let cfg = WKWebViewConfiguration()
        self.webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 1024, height: 1024), configuration: cfg)
        super.init()
        self.webView.navigationDelegate = self
        self.webView.setValue(false, forKey: "drawsBackground")
    }

    func start(svg: String) {
        let html = """
        <!doctype html>
        <html>
        <head><meta charset="utf-8"><style>
          html, body { margin: 0; padding: 0; width: 1024px; height: 1024px; background: transparent; overflow: hidden; }
          svg { display: block; width: 1024px; height: 1024px; }
        </style></head>
        <body>\(svg)</body>
        </html>
        """
        webView.loadHTMLString(html, baseURL: nil)
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
            let snapCfg = WKSnapshotConfiguration()
            snapCfg.rect = CGRect(x: 0, y: 0, width: 1024, height: 1024)
            snapCfg.snapshotWidth = 1024
            webView.takeSnapshot(with: snapCfg) { image, error in
                if let error {
                    fputs("WKWebView snapshot error: \(error.localizedDescription)\n", stderr)
                    exit(1)
                }
                guard let image,
                      let tiff = image.tiffRepresentation,
                      let rep = NSBitmapImageRep(data: tiff),
                      let cg = rep.cgImage else {
                    fputs("Failed to extract CGImage from snapshot\n", stderr)
                    exit(1)
                }

                let specs: [(String, Int)] = [
                    ("icon_16x16.png", 16),
                    ("icon_16x16@2x.png", 32),
                    ("icon_32x32.png", 32),
                    ("icon_32x32@2x.png", 64),
                    ("icon_128x128.png", 128),
                    ("icon_128x128@2x.png", 256),
                    ("icon_256x256.png", 256),
                    ("icon_256x256@2x.png", 512),
                    ("icon_512x512.png", 512),
                    ("icon_512x512@2x.png", 1024),
                ]
                do {
                    for (name, px) in specs {
                        guard let png = resizeImage(cg, to: px) else {
                            fputs("Failed to resize \(name)\n", stderr)
                            exit(1)
                        }
                        try png.write(to: self.outDir.appendingPathComponent(name))
                    }
                    exit(0)
                } catch {
                    fputs("Failed to write iconset: \(error.localizedDescription)\n", stderr)
                    exit(1)
                }
            }
        }
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
let renderer = SVGRenderer(outDir: outDir)
renderer.start(svg: svgText)

// Safety timeout
DispatchQueue.main.asyncAfter(deadline: .now() + 15.0) {
    fputs("Timed out rendering AppIcon.svg\n", stderr)
    exit(1)
}
app.run()
