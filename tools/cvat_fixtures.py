"""
tools/cvat_fixtures.py - a made-up clip in CVAT's "CVAT for video 1.1" format, shared by the tests of
tools/occluder_sheet.py and tools/agreement.py. The pilot clip's real exports replace it.
"""
import zipfile
from p23 import cvat as CV

N = 30                                          # CVAT frames 0..29


def scenario(bus_x1=600):
    """CVAT track -> (label, boxes (frame, x1, y1, x2, y2, outside, scene_hidden)). Our IDs are track + 1.
    0 two-wheeler passes behind the bus (1): at least half hidden on CVAT frames 12-19.
    2 car: scene_hidden ticked on CVAT frames 5-7, nothing boxed in front of it.
    3 car leaves the picture at the right edge (Outside on frames 4-8) and comes back: not an occlusion.
    4 pedestrian hidden by truck 5 on frames 10-15, but inside ignore region 6: not counted."""
    T = {k: (lab, []) for k, lab in enumerate(["two-wheeler", "bus", "car", "car", "pedestrian", "truck",
                                               "ignore_region"])}
    for f in range(N):
        T[0][1].append((f, 100 + 40 * f, 500, 140 + 40 * f, 560, False, False))
        T[1][1].append((f, bus_x1, 380, bus_x1 + 300, 620, False, False))
        T[2][1].append((f, 1300, 800, 1500, 900, False, 5 <= f <= 7))
        if f <= 3:
            T[3][1].append((f, 1700 + 40 * f, 700, 1800 + 40 * f, 760, False, False))
        elif f <= 8:
            T[3][1].append((f, 1820, 700, 1920, 760, True, False))
        else:
            T[3][1].append((f, 1820 - 30 * (f - 9), 700, 1920 - 30 * (f - 9), 760, False, False))
        T[4][1].append((f, 50, 100, 90, 200, False, False))
        if 10 <= f <= 15:
            T[5][1].append((f, 0, 50, 300, 260, False, False))
        elif 16 <= f <= 18:                      # three frames, so that a task with every third frame ends the track too
            T[5][1].append((f, 0, 50, 300, 260, True, False))
        T[6][1].append((f, 0, 0, 400, 300, False, None))
    return T


def write_xml(T, path, frames=range(N), filt="", size=N, picture_size=True):
    """picture_size=False writes the export as CVAT does for a task made from pictures, like ours: without a picture size."""
    labs = "".join(
        f"<label><name>{l}</name><type>rectangle</type><attributes>"
        + ("<attribute><name>scene_hidden</name><mutable>True</mutable><input_type>checkbox</input_type>"
           "<default_value>false</default_value><values>false\ntrue</values></attribute>" if l != "ignore_region" else "")
        + "</attributes></label>" for l in CV.LABELS)
    meta = (f"<meta><task><id>1</id><name>test</name><size>{size}</size><mode>interpolation</mode>"
            f"<start_frame>0</start_frame><stop_frame>{N - 1}</stop_frame><frame_filter>{filt}</frame_filter>"
            f"<labels>{labs}</labels>"
            + ("<original_size><width>1920</width><height>1080</height></original_size>" if picture_size else "")
            + "</task></meta>")
    keep = set(frames)
    trs = ""
    for tid, (lab, bs) in T.items():
        trs += f'<track id="{tid}" label="{lab}" source="manual">'
        for f, x1, y1, x2, y2, out, sh in bs:
            if f not in keep:
                continue
            a = "" if sh is None else f'<attribute name="scene_hidden">{"true" if sh else "false"}</attribute>'
            trs += (f'<box frame="{f}" keyframe="1" outside="{int(out)}" occluded="0" '
                    f'xtl="{x1:.2f}" ytl="{y1:.2f}" xbr="{x2:.2f}" ybr="{y2:.2f}" z_order="0">{a}</box>')
        trs += "</track>"
    xml = f'<?xml version="1.0" encoding="utf-8"?>\n<annotations><version>1.1</version>{meta}{trs}</annotations>'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("annotations.xml", xml)
    return path
