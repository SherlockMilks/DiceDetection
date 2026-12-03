import cv2
import numpy as np


def resize_to_min_side(image, min_side: int):
    if min_side <= 0:
        raise ValueError("A min_side értékének pozitív egész számnak kell lennie.")

    height, width = image.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("Érvénytelen képméret (0 szélesség vagy magasság).")

    if width < height:
        scale = min_side / width
        new_width = min_side
        new_height = max(1, int(round(height * scale)))
    else:
        scale = min_side / height
        new_height = min_side
        new_width = max(1, int(round(width * scale)))

    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(image, (new_width, new_height), interpolation=interpolation)


def show_debug_step(window_name: str, image, enabled: bool) -> bool:
    if not enabled:
        return True

    cv2.imshow(window_name, image)
    key = cv2.waitKey(0) & 0xFF
    cv2.destroyWindow(window_name)

    if key in (ord("q"), ord("Q"), 27):  # 27 = ESC
        return False
    return True


def extract_two_cubes(
        image,
        margin: int = 10,
        output_prefix: str = "kocka",
        debug: bool = False,
):
    if image is None or image.size == 0:
        raise ValueError("Érvénytelen bemeneti kép.")

    img_h, img_w = image.shape[:2]

    if not show_debug_step("0. Atmeretezett bemeneti kep", image, debug):
        return [], []

    # 1. Előkészítés: bilaterális szűrő a faerezet simítására élmegőrzéssel
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    smooth = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    if not show_debug_step(
            "1. Szurke + BilateralFilter", np.hstack([gray, smooth]), debug
    ):
        return [], []

    # 2. Adaptív küszöbölés
    thresh = cv2.adaptiveThreshold(
        smooth,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=71,
        C=20,
    )
    if not show_debug_step("2. Adaptiv kuszoboles", thresh, debug):
        return [], []

    # 3. Pöttyök és élek összekapcsolása egy-egy kocka-folttá
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel, iterations=2)

    # Finom zajszűrés
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel, iterations=1)
    if not show_debug_step("3. Osszekapcsolt kockak", cleaned, debug):
        return [], []

    # 4. Külső kontúrok keresése és konvex burok a hiányzó belső részek kitöltéséhez
    contours, _ = cv2.findContours(
        cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    min_area = img_w * img_h * 0.001
    hulls = []
    for c in contours:
        hull = cv2.convexHull(c)
        if cv2.contourArea(hull) >= min_area:
            hulls.append(hull)

    if len(hulls) < 2:
        raise ValueError(
            f"Csak {len(hulls)} darab kockát sikerült elkülöníteni (2 helyett)."
        )

    # 5. A két legnagyobb kocka kiválasztása, balról jobbra rendezve
    top_two = sorted(hulls, key=cv2.contourArea, reverse=True)[:2]
    raw_boxes = [cv2.boundingRect(h) for h in top_two]
    raw_boxes.sort(key=lambda b: b[0])

    padded_boxes = []
    for x, y, w, h in raw_boxes:
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(img_w, x + w + margin)
        y2 = min(img_h, y + h + margin)
        padded_boxes.append((x1, y1, x2 - x1, y2 - y1))

    if debug:
        boxes_vis = image.copy()
        for idx, ((x, y, w, h), (x1, y1, pw, ph)) in enumerate(
                zip(raw_boxes, padded_boxes), start=1
        ):
            cv2.rectangle(boxes_vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.rectangle(boxes_vis, (x1, y1), (x1 + pw, y1 + ph), (255, 0, 0), 2)
            cv2.putText(
                boxes_vis,
                f"#{idx}",
                (x1, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2,
            )
        if not show_debug_step("5. Kivalasztott kockak + 10px margo", boxes_vis, debug):
            return [], []

    crops = []
    for idx, (x1, y1, pw, ph) in enumerate(padded_boxes, start=1):
        crop = image[y1: y1 + ph, x1: x1 + pw].copy()
        crops.append(crop)

        if debug:
            out_path = f"{output_prefix}_{idx}.png"
            cv2.imwrite(out_path, crop)
            if not show_debug_step(f"6. Kivagott kocka #{idx}", crop, debug):
                return crops, padded_boxes[: len(crops)]

    return crops, padded_boxes


def _evaluate_mask(mask, response_img, min_side: int):
    """Pontozza a maszkot a rajta található szabályosabb kör/ellipszis pöttyök alapján."""
    h, w = mask.shape[:2]
    min_area = (min_side * 0.05) ** 2 * np.pi * 0.35
    max_area = (min_side * 0.22) ** 2 * np.pi

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    valid_circs = []
    valid_strengths = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_area <= area <= max_area):
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter <= 0:
            continue

        # 1. Szigorúbb körkörösség (1.0 = tökéletes kör)
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity < 0.62:
            continue

        # 2. Ellipszis illesztés: ne legyen túlságosan elnyúlt csík
        if len(cnt) >= 5:
            (_, _), (ma, MA), _ = cv2.fitEllipse(cnt)
            axis_ratio = min(ma, MA) / max(ma, MA) if max(ma, MA) > 0 else 0.0
            if axis_ratio < 0.50:
                continue

        # 3. Befoglaló téglalap kitöltöttsége (extent): szabályos foltoknál magasabb
        _, _, bw, bh = cv2.boundingRect(cnt)
        if bw <= 0 or bh <= 0:
            continue
        extent = area / float(bw * bh)
        if extent < 0.50:
            continue

        moments = cv2.moments(cnt)
        if moments["m00"] == 0:
            continue
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        if not (w * 0.10 <= cx <= w * 0.90 and h * 0.08 <= cy <= h * 0.90):
            continue

        cnt_mask = np.zeros_like(mask)
        cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
        mean_strength = cv2.mean(response_img, mask=cnt_mask)[0]

        valid_circs.append(circularity)
        valid_strengths.append(mean_strength)

    count = len(valid_circs)
    if count == 0:
        return -1.0, 0

    effective_count = min(count, 12)
    count_score = effective_count * 12.0
    avg_circ = float(np.mean(valid_circs)) * 35.0
    avg_strength = float(np.mean(valid_strengths)) * 0.25

    total_score = count_score + avg_circ + avg_strength
    return total_score, count


def count_dice_pips(cube_image, debug: bool = False):
    """Automatikusan kiválasztja a jobb küszöbölési irányt (dark/light),

    és csak azon számolja meg a felső lap pöttyeit.
    """
    if cube_image is None or cube_image.size == 0:
        raise ValueError("Érvénytelen kockakép.")

    h, w = cube_image.shape[:2]
    min_side = min(h, w)
    gray = cv2.cvtColor(cube_image, cv2.COLOR_BGR2GRAY)

    # 1. Simítás
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    if not show_debug_step("1. Blurred gray", blurred, debug):
        return 0, [], cube_image.copy()

    # 2. Black-hat (sötét pöttyök) és Top-hat (világos pöttyök) előállítása
    ksize = max(11, int(round(min_side * 0.14)) | 1)
    pip_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    blackhat = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, pip_kernel)
    tophat = cv2.morphologyEx(blurred, cv2.MORPH_TOPHAT, pip_kernel)

    def build_mask(resp):
        max_val = float(np.max(resp))
        if max_val < 18.0:
            return np.zeros_like(resp)
        _, m = cv2.threshold(resp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        strong = cv2.threshold(
            resp, int(max_val * 0.30), 255, cv2.THRESH_BINARY
        )[1]
        cleaned = cv2.bitwise_and(m, strong)
        open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, open_k, iterations=1)

    dark_mask = build_mask(blackhat)
    light_mask = build_mask(tophat)

    # 3. Automatikus döntés: melyik maszk ad jobb pötty-jelölteket?
    dark_score, dark_cnt = _evaluate_mask(dark_mask, blackhat, min_side)
    light_score, light_cnt = _evaluate_mask(light_mask, tophat, min_side)

    if dark_score >= light_score:
        chosen_name = "dark"
        chosen_mask = dark_mask
    else:
        chosen_name = "light"
        chosen_mask = light_mask

    if debug:
        print(
            f"[MASZK VALASZTAS] dark: pont={dark_score:.1f} (jelolt={dark_cnt}) | "
            f"light: pont={light_score:.1f} (jelolt={light_cnt}) -> Valasztott: {chosen_name.upper()}"
        )
        comp = np.hstack([dark_mask, light_mask])
        if not show_debug_step(
                f"2. Dark (bal) vs Light (jobb) -> Gyoztes: {chosen_name.upper()}",
                comp,
                debug,
        ):
            return 0, [], cube_image.copy()

    # 4. Kontúrkeresés KIZÁRÓLAG a kiválasztott maszkra
    min_area = (min_side * 0.05) ** 2 * np.pi * 0.35
    max_area = (min_side * 0.20) ** 2 * np.pi

    search_vis = cv2.cvtColor(chosen_mask, cv2.COLOR_GRAY2BGR)
    raw_candidates = []
    rejected_items = []

    contours, _ = cv2.findContours(
        chosen_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    for cnt in contours:
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        circularity = (
            (4 * np.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0.0
        )

        moments = cv2.moments(cnt)
        if moments["m00"] == 0:
            continue
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        ix, iy = int(round(cx)), int(round(cy))

        cv2.drawContours(search_vis, [cnt], -1, (255, 255, 0), 1)

        reject_reason = None
        if not (min_area <= area <= max_area):
            reject_reason = f"area:{area:.0f}"
        elif circularity < 0.45:
            reject_reason = f"circ:{circularity:.2f}"
        elif not (w * 0.12 <= cx <= w * 0.88 and h * 0.08 <= cy <= h * 0.85):
            reject_reason = "edge"

        if reject_reason is not None:
            rejected_items.append((cx, cy, reject_reason))
            cv2.circle(search_vis, (ix, iy), 5, (0, 0, 255), 2)
            cv2.putText(
                search_vis,
                reject_reason,
                (ix + 6, iy - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 0, 255),
                1,
            )
            continue

        raw_candidates.append((cx, cy, area))
        cv2.circle(search_vis, (ix, iy), 5, (0, 255, 0), 1)

    if not show_debug_step(
            f"3. Konturkereses ({chosen_name}) - zold=ok, piros=elutasitva",
            search_vis,
            debug,
    ):
        return 0, [], cube_image.copy()

    # 5. Csak a felső lap pöttyeinek megtartása
    if len(raw_candidates) >= 2:
        by_y = sorted(raw_candidates, key=lambda p: p[1])
        anchor_y = np.mean([p[1] for p in by_y[:2]])
        top_face_pips = [
            p for p in raw_candidates if -h * 0.12 <= (p[1] - anchor_y) <= h * 0.27
        ]
        non_top_pips = [
            p
            for p in raw_candidates
            if not (-h * 0.12 <= (p[1] - anchor_y) <= h * 0.27)
        ]
    elif len(raw_candidates) == 1:
        top_face_pips = raw_candidates
        non_top_pips = []
    else:
        top_face_pips = []
        non_top_pips = []

    vis = cube_image.copy()
    for cx, cy, reason in rejected_items:
        cv2.circle(vis, (int(round(cx)), int(round(cy))), 5, (0, 0, 255), 1)
    for cx, cy, _ in non_top_pips:
        cv2.circle(vis, (int(round(cx)), int(round(cy))), 6, (255, 0, 255), 2)
    for idx, (cx, cy, _) in enumerate(top_face_pips, start=1):
        ix, iy = int(round(cx)), int(round(cy))
        cv2.circle(vis, (ix, iy), 6, (0, 255, 0), 2)
        cv2.putText(
            vis,
            str(idx),
            (ix + 7, iy - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
        )

    if debug:
        print(
            f"  [{chosen_name.upper()}] Talalt: {len(raw_candidates)}, "
            f"Felso lap: {len(top_face_pips)}, Elutasitva: {len(rejected_items)}"
        )
    show_debug_step("4. Vegso felso lap pottyei", vis, debug)

    centers = [(round(cx, 1), round(cy, 1)) for cx, cy, _ in top_face_pips]
    return len(top_face_pips), centers, vis


def new_opencv_method(path, debug=False):
    if debug:
        print(f"viszgált kép: {path}")
    original = cv2.imread(path)
    if original is None:
        raise FileNotFoundError(f"Nem sikerült betölteni a képet: {path}")

    resized = resize_to_min_side(original, min_side=800)
    output = resized.copy()
    image_height, image_width = resized.shape[:2]

    crops, boxes = extract_two_cubes(resized, margin=20, debug=debug)
    if debug:
        print(f"Kivágott kockák száma: {len(crops)}")

    total = 0
    detections = []

    for idx, (crop, (x, y, w, h)) in enumerate(zip(crops, boxes), start=1):
        if crop is None or crop.size == 0:
            continue

        crop_h, crop_w = crop.shape[:2]
        resized_cube = resize_to_min_side(crop, min_side=200)
        cube_h, cube_w = resized_cube.shape[:2]

        count, centers, _ = count_dice_pips(resized_cube, debug=debug)
        if debug:
            print(f"kocka_{idx}: {count} pötty -> {centers}")

        # Pötty-középpontok visszaskálázása a crop méretére, majd eltolása az output képen
        scale_x = crop_w / float(cube_w)
        scale_y = crop_h / float(cube_h)

        for cx, cy in centers:
            out_x = int(round(x + cx * scale_x))
            out_y = int(round(y + cy * scale_y))
            cv2.circle(output, (out_x, out_y), 5, (0, 255, 255), -1)
            cv2.circle(output, (out_x, out_y), 7, (0, 0, 255), 2)

        total += count
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            output,
            f"Dice {idx}: {count}",
            (x, max(20, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )

        class_id = count - 1 if count > 0 else -1
        detections.append({
            "class_id": class_id,
            "bbox": [
                (x + w / 2) / image_width,
                (y + h / 2) / image_height,
                w / image_width,
                h / image_height,
            ],
        })

    cv2.putText(
        output,
        f"Total: {total}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )

    sorted_detections = sorted(detections, key=lambda x: x["class_id"])
    #if debug:
    print(f"Img: {path}")
    print(f"Dectections: {detections}")
    print(f"Sorted Dectections: {sorted_detections}")
    print(f"Total: {total}")
    return output, total, sorted_detections


#new_opencv_method("P1010504.JPG", True)
#new_opencv_method("C:/Users/banhi\OneDrive\Dokumentumok\DiceDetection\data\dice_yolo\images/test/src1_P1010593.JPG", True)
