import AppKit
import CoreGraphics
import Foundation

// Renders the dotfun LED Mapping Studio brand mark into a full macOS .iconset directory.
guard CommandLine.arguments.count >= 2 else {
    fputs("Usage: swift RenderIcon.swift <output.iconset>\n", stderr)
    exit(2)
}

let outDir = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

func renderIcon(size: Int) -> Data? {
    let s = CGFloat(size)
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

    ctx.setAllowsAntialiasing(true)
    ctx.setShouldAntialias(true)
    ctx.interpolationQuality = .high

    // Standard macOS Big Sur+ icon inset (~9.5% margin)
    let pad = s * 0.095
    let box = CGRect(x: pad, y: pad, width: s - pad * 2, height: s - pad * 2)
    let cornerRadius = box.width * 0.225

    // Subtle drop shadow under the icon tile
    ctx.saveGState()
    ctx.setShadow(
        offset: CGSize(width: 0, height: -s * 0.015),
        blur: s * 0.035,
        color: CGColor(red: 0, green: 0, blue: 0, alpha: 0.35)
    )
    let bgPath = CGPath(roundedRect: box, cornerWidth: cornerRadius, cornerHeight: cornerRadius, transform: nil)
    ctx.addPath(bgPath)
    ctx.setFillColor(CGColor(red: 0x10 / 255.0, green: 0x0F / 255.0, blue: 0x0F / 255.0, alpha: 1.0))
    ctx.fillPath()
    ctx.restoreGState()

    // Subtle inner rim highlight
    ctx.saveGState()
    ctx.addPath(bgPath)
    ctx.setStrokeColor(CGColor(red: 1.0, green: 0xFB / 255.0, blue: 0xED / 255.0, alpha: 0.14))
    ctx.setLineWidth(max(1.0, s * 0.008))
    ctx.strokePath()
    ctx.restoreGState()

    // Coordinate transform from favicon.svg 64x64 viewBox (top-left origin) into CoreGraphics bottom-left origin
    func pt(_ vx: CGFloat, _ vy: CGFloat) -> CGPoint {
        let x = box.minX + (vx / 64.0) * box.width
        let y = box.minY + ((64.0 - vy) / 64.0) * box.height
        return CGPoint(x: x, y: y)
    }
    let scale = box.width / 64.0

    // Main ring: cx=32, cy=28, r=14, stroke="#FFFBED", stroke-width=7
    ctx.saveGState()
    let ringCenter = pt(32, 28)
    let ringRect = CGRect(
        x: ringCenter.x - 14 * scale,
        y: ringCenter.y - 14 * scale,
        width: 28 * scale,
        height: 28 * scale
    )
    ctx.setStrokeColor(CGColor(red: 1.0, green: 0xFB / 255.0, blue: 0xED / 255.0, alpha: 1.0))
    ctx.setLineWidth(7.0 * scale)
    ctx.strokeEllipse(in: ringRect)
    ctx.restoreGState()

    // Bottom accent bar: (20, 50) -> (44, 50), stroke="#FF3C00", stroke-width=6.5, linecap=round
    ctx.saveGState()
    ctx.setStrokeColor(CGColor(red: 1.0, green: 0x3C / 255.0, blue: 0.0, alpha: 1.0))
    ctx.setLineWidth(6.5 * scale)
    ctx.setLineCap(.round)
    ctx.move(to: pt(20, 50))
    ctx.addLine(to: pt(44, 50))
    ctx.strokePath()
    ctx.restoreGState()

    // LED accent dot with subtle warm glow: cx=48, cy=15, r=4.5, fill="#FF3C00"
    ctx.saveGState()
    ctx.setShadow(
        offset: .zero,
        blur: 4.0 * scale,
        color: CGColor(red: 1.0, green: 0x3C / 255.0, blue: 0.0, alpha: 0.65)
    )
    let dotCenter = pt(48, 15)
    let dotRect = CGRect(
        x: dotCenter.x - 4.5 * scale,
        y: dotCenter.y - 4.5 * scale,
        width: 9.0 * scale,
        height: 9.0 * scale
    )
    ctx.setFillColor(CGColor(red: 1.0, green: 0x3C / 255.0, blue: 0.0, alpha: 1.0))
    ctx.fillEllipse(in: dotRect)
    ctx.restoreGState()

    guard let cgImage = ctx.makeImage() else { return nil }
    let rep = NSBitmapImageRep(cgImage: cgImage)
    return rep.representation(using: .png, properties: [:])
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

for (name, px) in specs {
    guard let data = renderIcon(size: px) else {
        fputs("Failed to render \(name)\n", stderr)
        exit(1)
    }
    try data.write(to: outDir.appendingPathComponent(name))
}
