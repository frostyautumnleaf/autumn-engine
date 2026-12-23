#!/usr/bin/env python3
# Synthetic 1920x1080 test pictures (deterministic), each as PNG and JPEG (quality 90), with something to check in the
# model's answer:
#   ui      an application window: a table of items and "Total: $1,284.50"
#   chart   a bar chart "Visitors per day", Thursday highest (25)
#   scene   a drawn landscape: sun, hills, a red house, three trees
#   noise   colour noise (the hardest case for PNG) with the word AUTUMN in large letters
# usage: python3 make_pictures.py OUT_DIR
import os, random, sys
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
out = sys.argv[1] if len(sys.argv) > 1 else "pictures"
os.makedirs(out, exist_ok=True)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(size, bold=False):
    try:
        return ImageFont.truetype(BOLD if bold else FONT, size)
    except OSError:
        return ImageFont.load_default(size)


def ui():
    im = Image.new("RGB", (W, H), (236, 239, 244))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 64], fill=(46, 52, 64))
    d.text((24, 14), "Invoice Manager - Q3 2026", font=font(32, True), fill=(236, 239, 244))
    d.rectangle([0, 64, 320, H], fill=(59, 66, 82))
    for i, s in enumerate(["Dashboard", "Invoices", "Customers", "Reports", "Settings"]):
        y = 110 + i * 70
        if s == "Invoices":
            d.rectangle([0, y - 14, 320, y + 46], fill=(94, 129, 172))
        d.text((36, y), s, font=font(30), fill=(236, 239, 244))
    d.text((380, 100), "Invoice #10427 - Northwind Traders", font=font(40, True), fill=(46, 52, 64))
    cols = [380, 1000, 1250, 1550]
    d.rectangle([360, 190, 1860, 250], fill=(216, 222, 233))
    for x, s in zip(cols, ["Item", "Qty", "Unit price", "Amount"]):
        d.text((x, 200), s, font=font(32, True), fill=(46, 52, 64))
    rows = [("Ergonomic chair", 3, 189.00), ("Standing desk", 1, 449.50), ("Monitor arm", 4, 62.25), ("Desk lamp", 1, 19.00)]
    total = 0.0
    for i, (name, q, p) in enumerate(rows):
        y = 280 + i * 80
        amt = q * p
        total += amt
        if i % 2:
            d.rectangle([360, y - 16, 1860, y + 56], fill=(229, 233, 240))
        for x, s in zip(cols, [name, str(q), "$%.2f" % p, "$%.2f" % amt]):
            d.text((x, y), s, font=font(32), fill=(46, 52, 64))
    assert abs(total - 1284.50) < 1e-9, total
    d.line([360, 620, 1860, 620], fill=(76, 86, 106), width=3)
    d.text((1250, 650), "Total: $1,284.50", font=font(44, True), fill=(191, 97, 106))
    for x, s, c in [(1380, "Cancel", (216, 222, 233)), (1640, "Save", (94, 129, 172))]:
        d.rounded_rectangle([x, 900, x + 220, 980], radius=12, fill=c)
        d.text((x + 50, 918), s, font=font(36, True), fill=(46, 52, 64) if s == "Cancel" else (255, 255, 255))
    return im


def chart():
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((620, 40), "Visitors per day", font=font(56, True), fill=(30, 30, 30))
    days = [("Mon", 12), ("Tue", 19), ("Wed", 7), ("Thu", 25), ("Fri", 15)]
    x0, y0, scale = 260, 940, 30
    d.line([x0 - 20, y0, 1800, y0], fill=(0, 0, 0), width=4)
    d.line([x0 - 20, y0, x0 - 20, 160], fill=(0, 0, 0), width=4)
    for v in range(0, 30, 5):
        y = y0 - v * scale
        d.line([x0 - 30, y, x0 - 20, y], fill=(0, 0, 0), width=3)
        d.text((x0 - 90, y - 18), str(v), font=font(30), fill=(0, 0, 0))
    colors = [(76, 114, 176), (221, 132, 82), (85, 168, 104), (196, 78, 82), (129, 114, 179)]
    for i, ((s, v), c) in enumerate(zip(days, colors)):
        x = x0 + 60 + i * 300
        d.rectangle([x, y0 - v * scale, x + 180, y0], fill=c)
        d.text((x + 55, y0 + 20), s, font=font(40), fill=(0, 0, 0))
        d.text((x + 65, y0 - v * scale - 50), str(v), font=font(36, True), fill=(0, 0, 0))
    return im


def scene():
    im = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(im)
    for y in range(H):   # sky to ground gradient
        t = y / H
        d.line([0, y, W, y], fill=(int(110 + 100 * t), int(170 + 60 * t), int(235 - 40 * t)))
    d.ellipse([1550, 90, 1750, 290], fill=(255, 214, 64))
    d.ellipse([-400, 600, 1100, 1500], fill=(96, 160, 72))
    d.ellipse([700, 650, 2400, 1600], fill=(80, 140, 60))
    d.rectangle([0, 900, W, H], fill=(86, 150, 66))
    d.rectangle([820, 560, 1180, 860], fill=(178, 34, 34))   # the house
    d.polygon([(790, 570), (1000, 400), (1210, 570)], fill=(110, 60, 40))
    d.rectangle([960, 720, 1040, 860], fill=(90, 50, 30))
    d.rectangle([860, 620, 930, 690], fill=(200, 230, 255))
    d.rectangle([1070, 620, 1140, 690], fill=(200, 230, 255))
    for x in (300, 1400, 1650):   # three trees
        d.rectangle([x - 18, 700, x + 18, 880], fill=(100, 70, 40))
        d.ellipse([x - 110, 520, x + 110, 740], fill=(34, 110, 50))
    return im


def noise():
    rnd = random.Random(7)
    im = Image.frombytes("RGB", (W, H), bytes(rnd.getrandbits(8) for _ in range(W * H * 3)))
    d = ImageDraw.Draw(im)
    d.rectangle([360, 330, 1560, 750], fill=(255, 255, 255))
    d.text((430, 400), "AUTUMN", font=font(260, True), fill=(200, 40, 20))
    return im


for name, fn in [("ui", ui), ("chart", chart), ("scene", scene), ("noise", noise)]:
    im = fn()
    assert im.size == (W, H)
    im.save(os.path.join(out, name + ".png"), optimize=False)
    im.save(os.path.join(out, name + ".jpg"), quality=90)
    print(name, os.path.getsize(os.path.join(out, name + ".png")), os.path.getsize(os.path.join(out, name + ".jpg")))
