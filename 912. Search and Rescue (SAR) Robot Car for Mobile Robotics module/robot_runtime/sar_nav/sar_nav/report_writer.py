"""End-of-run report: CSV + TXT + PDF (map with the boards found, and a photo of each board).

Called by mission_node when the mission finishes (and on Ctrl+C), and usable on its own to rebuild the files
from a saved report JSON:

  ros2 run sar_nav make_report                       # newest ~/sar_reports/report_*.json
  ros2 run sar_nav make_report ~/sar_reports/report_20261209_101500.json [--map ~/ros2_ws/src/sar_nav/maps/map.yaml]

Output folder: ~/sar_reports/run_<start time>/ with report.csv, report.txt, report.pdf, report.json and
photos/ (copies of the perception snapshots), plus ~/sar_reports/LATEST -> that folder.
Python 3.8 / matplotlib 3.7 (no reportlab needed).
"""
import csv
import math
import glob
import json
import os
import shutil
import sys
import time

LABEL_TEXT = {'SAFE': 'Normal survivor (safe)', 'INJURED': 'Injured survivor', 'THREAT': 'Threat (gunman)',
              'HOSTAGE': 'Hostage'}
LABEL_RGB = {'SAFE': (0.24, 0.75, 0.24), 'INJURED': (1.0, 0.55, 0.0), 'THREAT': (0.85, 0.1, 0.1),
             'HOSTAGE': (0.75, 0.25, 0.75)}


def _load_map(map_yaml):
    """map.yaml -> (image as float array, resolution, origin x, origin y) or None."""
    if not map_yaml or not os.path.exists(map_yaml):
        return None
    try:
        import yaml
        import numpy as np
        import cv2
        m = yaml.safe_load(open(map_yaml))
        img_path = m['image'] if os.path.isabs(m['image']) else os.path.join(os.path.dirname(map_yaml), m['image'])
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        return np.flipud(img), float(m['resolution']), float(m['origin'][0]), float(m['origin'][1])
    except Exception:  # noqa: BLE001
        return None


def to_start_frame(rep, x, y):
    """Map -> scoring frame: origin at the start square's centre, x along the car's start heading, y to its left.
    None if the start pose is unknown."""
    sp = rep.get('start_pose') or []
    if len(sp) != 3:
        return None
    dx, dy = x - sp[0], y - sp[1]
    c, s = math.cos(sp[2]), math.sin(sp[2])
    return round(dx * c + dy * s, 3), round(-dx * s + dy * c, 3)


# Room frame of the answer sheet (cm): origin = room corner at the RED square (mat corner against the two walls),
# +x along the short 638 cm edge towards YELLOW, +y along the long 972 cm edge towards GREEN.
# Fitted (rigid, least squares) from the four square centres in config/waypoints.yaml to where they sit in a
# 638 x 972 cm room (squares in the corners): rotation 179.96 deg, residuals 6-9 cm. Change if the map is rebuilt.
ROOM_TX_M, ROOM_TY_M, ROOM_ROT_RAD = 3.21908, 4.64348, math.radians(179.9574)


def to_room_cm(x, y):
    """Map (m) -> room frame (cm, rounded to whole cm)."""
    c, s = math.cos(ROOM_ROT_RAD), math.sin(ROOM_ROT_RAD)
    return int(round((c * x - s * y + ROOM_TX_M) * 100)), int(round((s * x + c * y + ROOM_TY_M) * 100))


def confidence(t):
    """Ranking for the answer file (only the first 12 entries are scored): more reports, then a clearer vote."""
    return (min(int(t.get('reports', 1) or 1), 10), float(t.get('label_share', 0) or 0))


def write_all(rep, base_dir, map_yaml=None, waypoints=None, log=print):
    """rep: the mission's report dict (targets, exit_color, ..., optional trail [[x, y], ...]).
    Returns the output folder."""
    stamp = rep.get('start_stamp') or time.strftime('%Y%m%d_%H%M%S')
    out = os.path.join(os.path.expanduser(base_dir), 'run_%s' % stamp)
    os.makedirs(os.path.join(out, 'photos'), exist_ok=True)
    targets = list(rep.get('targets', []))

    # photos: copy the snapshots next to the report so the folder is self-contained
    for t in targets:
        src = t.get('snapshot')
        if src and os.path.exists(src):
            dst = os.path.join(out, 'photos', 'target_%02d_%s.jpg' % (t['id'], t['label'].lower()))
            try:
                shutil.copyfile(src, dst)
                t['photo'] = os.path.join('photos', os.path.basename(dst))
            except OSError:
                pass

    with open(os.path.join(out, 'report.json'), 'w') as f:
        json.dump(rep, f, indent=2)

    # ---------------------------------------------------------------- CSV
    for t in targets:
        st = to_start_frame(rep, float(t['x']), float(t['y']))
        t['x_start'], t['y_start'] = st if st else ('', '')
    cols = ['id', 'label', 'description', 'x_start_m', 'y_start_m', 'x_map_m', 'y_map_m', 'label_share', 'reports',
            'first_seen_s', 'photo']
    with open(os.path.join(out, 'report.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for t in targets:
            w.writerow([t['id'], t['label'], LABEL_TEXT.get(t['label'], t['label']), t['x_start'], t['y_start'],
                        t['x'], t['y'], t.get('label_share', ''), t.get('reports', ''), t.get('first_seen_s', ''),
                        t.get('photo', '')])

    # answer file for the judges: "LABEL, x, y" in the room frame (cm), at most 12, most confident first, no header
    ranked = sorted(targets, key=confidence, reverse=True)[:12]
    with open(os.path.join(out, 'answer.csv'), 'w') as f:
        for t in ranked:
            xr, yr = to_room_cm(t['x'], t['y'])
            f.write('%s, %d, %d\n' % (str(t['label']).upper(), xr, yr))    # e.g. INJURED, 24, 37
    with open(os.path.join(out, 'answer_extra.txt'), 'w') as f:
        f.write('exit_color, %s\nstart_color, %s\nelapsed_s, %s\nfinished, %s\n' % (
            rep.get('exit_color') or 'not read', rep.get('start_color', ''), rep.get('elapsed_s', ''),
            rep.get('finished', '')))

    # ---------------------------------------------------------------- TXT
    counts = {}
    for t in targets:
        counts[t['label']] = counts.get(t['label'], 0) + 1
    lines = [
        'SEARCH AND RESCUE MISSION REPORT',
        '=' * 60,
        'Run started:        %s' % rep.get('start_time', stamp),
        'Start square:       %s' % rep.get('start_color', '?'),
        'Mission time:       %s s' % rep.get('elapsed_s', '?'),
        'Finished because:   %s' % (rep.get('finished') or 'still running / stopped by hand'),
        'Exit colour (star): %s' % (rep.get('exit_color') or 'NOT READ'),
        'Viewpoints visited: %s' % rep.get('viewpoints_visited', '?'),
        '',
        'Boards found: %d   (%s)' % (len(targets), ', '.join('%s x%d' % (k, v) for k, v in sorted(counts.items())) or 'none'),
        '-' * 60,
        '%-4s %-26s %8s %8s %8s %8s %6s %6s' % ('ID', 'Classification', 'x [m]', 'y [m]', 'x map', 'y map',
                                                 'share', 'seen@s'),
    ]
    for t in targets:
        lines.append('%-4d %-26s %8s %8s %8.2f %8.2f %6.2f %6s' % (
            t['id'], LABEL_TEXT.get(t['label'], t['label']), t['x_start'], t['y_start'], t['x'], t['y'],
            float(t.get('label_share', 0)), t.get('first_seen_s', '')))
    lines += ['-' * 60, 'x, y: start frame (metres): origin = start square centre, x = car start heading, y = left.',
              'x map, y map: map frame.  share: fraction of the classifier votes for this label.',
              'answer.csv: LABEL, x, y in cm, room frame (0,0 = room corner at red, +x towards yellow (638), +y towards green (972)), at most 12.',
              'Photos: photos/ folder; PDF: report.pdf']
    with open(os.path.join(out, 'report.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')

    # ---------------------------------------------------------------- PDF
    try:
        _write_pdf(os.path.join(out, 'report.pdf'), rep, targets, lines, out, map_yaml, waypoints)
    except Exception as e:  # noqa: BLE001 - CSV/TXT are already written
        log('PDF not written: %r' % (e,))

    latest = os.path.join(os.path.expanduser(base_dir), 'LATEST')
    try:
        if os.path.islink(latest) or os.path.exists(latest):
            os.remove(latest)
        os.symlink(out, latest)
    except OSError:
        pass
    return out


def _write_pdf(path, rep, targets, lines, out, map_yaml, waypoints):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.image as mpimg

    with PdfPages(path) as pdf:
        # page 1: summary + map
        fig = plt.figure(figsize=(8.27, 11.69))     # A4 portrait
        fig.text(0.07, 0.96, 'Search and Rescue Mission Report', fontsize=18, weight='bold', va='top')
        fig.text(0.07, 0.93, '\n'.join(lines[2:8]), fontsize=9, family='monospace', va='top')
        ax = fig.add_axes([0.07, 0.33, 0.86, 0.46])
        mp = _load_map(map_yaml)
        if mp is not None:
            img, res, ox, oy = mp
            ax.imshow(img, cmap='gray', origin='lower', extent=[ox, ox + img.shape[1] * res, oy, oy + img.shape[0] * res])
        trail = rep.get('trail') or []
        if len(trail) > 1:
            ax.plot([p[0] for p in trail], [p[1] for p in trail], '-', color=(0.2, 0.4, 1.0), lw=1, alpha=0.7, label='path driven')
        for name, xy in (waypoints or {}).items():
            col = {'red': 'r', 'green': 'g', 'blue': 'b', 'yellow': 'y'}.get(name, 'k')
            ax.plot(xy[0], xy[1], 's', ms=11, mfc='none', mec=col, mew=2)
        for t in targets:
            c = LABEL_RGB.get(t['label'], (0, 0, 0))
            ax.plot(t['x'], t['y'], 'o', ms=12, color=c, mec='k')
            ax.annotate('#%d %s' % (t['id'], t['label']), (t['x'], t['y']), xytext=(6, 6), textcoords='offset points',
                        fontsize=8, weight='bold', color='k',
                        bbox=dict(boxstyle='round,pad=0.15', fc='white', alpha=0.8, lw=0))
        if targets or trail:
            xs = [t['x'] for t in targets] + [p[0] for p in trail]
            ys = [t['y'] for t in targets] + [p[1] for p in trail]
            for xy in (waypoints or {}).values():
                xs.append(xy[0]); ys.append(xy[1])
            ax.set_xlim(min(xs) - 1.0, max(xs) + 1.0)
            ax.set_ylim(min(ys) - 1.0, max(ys) + 1.0)
        ax.set_aspect('equal')
        ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]')
        ax.set_title('Boards found (map frame); squares = start/exit squares', fontsize=10)
        if len(trail) > 1:
            ax.legend(loc='lower right', fontsize=8)
        tbl = [l for l in lines[9:] if l.strip()]
        fig.text(0.07, 0.265, '\n'.join(tbl[:24]), fontsize=8, family='monospace', va='top')
        pdf.savefig(fig); plt.close(fig)

        # photo pages: 6 per page
        per = 6
        for k in range(0, len(targets), per):
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.07, 0.97, 'Board photos (closest view from the car camera)', fontsize=13, weight='bold', va='top')
            for i, t in enumerate(targets[k:k + per]):
                ax = fig.add_axes([0.06 + (i % 2) * 0.47, 0.64 - (i // 2) * 0.30, 0.42, 0.26])
                ax.axis('off')
                photo = t.get('photo')
                if photo and os.path.exists(os.path.join(out, photo)):
                    ax.imshow(mpimg.imread(os.path.join(out, photo)))
                else:
                    ax.text(0.5, 0.5, 'no photo', ha='center', va='center', transform=ax.transAxes)
                ax.set_title('#%d  %s\n(%.2f, %.2f) m, share %.2f' % (
                    t['id'], LABEL_TEXT.get(t['label'], t['label']), t['x'], t['y'], float(t.get('label_share', 0))),
                    fontsize=9, color=LABEL_RGB.get(t['label'], 'k'))
            pdf.savefig(fig); plt.close(fig)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('json', nargs='?', help='report JSON (default: newest ~/sar_reports/report_*.json)')
    ap.add_argument('--map', default=None, help='map.yaml for the PDF map page')
    ap.add_argument('--out', default='~/sar_reports')
    a = ap.parse_args(argv)
    path = a.json
    if not path:
        files = sorted(glob.glob(os.path.expanduser('~/sar_reports/report_*.json')))
        if not files:
            sys.exit('no ~/sar_reports/report_*.json found')
        path = files[-1]
    rep = json.load(open(path))
    if 'start_stamp' not in rep:
        b = os.path.basename(path)
        if b.startswith('report_'):
            rep['start_stamp'] = b[len('report_'):-len('.json')]
    m = a.map
    if not m:
        try:
            from ament_index_python.packages import get_package_share_directory
            m = os.path.join(get_package_share_directory('sar_nav'), 'maps', 'map.yaml')
        except Exception:  # noqa: BLE001
            m = None
    out = write_all(rep, a.out, m, rep.get('waypoints'))
    print('report written to', out)
    for f in ('report.csv', 'report.txt', 'report.pdf'):
        print('  ', os.path.join(out, f), 'OK' if os.path.exists(os.path.join(out, f)) else 'MISSING')


if __name__ == '__main__':
    main()
