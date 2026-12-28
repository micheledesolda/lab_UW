"""Launch the local lab_UW application."""

import argparse
import base64
import json
import mimetypes
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import parse_qsl, urlsplit

import numpy as np

from lab_uw.configuration.inspection_controls import inspection_defaults, live_options
from lab_uw.data_io.experimental import ExperimentalData
from lab_uw.data_io.mechanical import MechanicalData
from lab_uw.data_io.project import inventory, resolve_timing
from lab_uw.data_io.ultrasonic import UltrasonicData
from lab_uw.processing.parameters import RecordSelection
from lab_uw.processing.windows import evaluate_snr
from lab_uw.visualization.desktop import choose_directory
from lab_uw.visualization.experimental import (
    display_indices,
    figure_output,
    inspection_figure,
    stress_series,
)
from lab_uw.visualization.interactive import ArrivalPicks, configure_backend

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "lab_uw/visualization"
STATIC = {
    "app.html",
    "app.css",
    "app.js",
    "reference.js",
    "inspection.html",
    "inspection.js",
}


def _project(server, root: Path) -> dict:
    files, mechanical = inventory(root)
    server.description = server.revision = None
    server.indices = {}
    server.overviews = {}
    server.series = None
    server.files = files
    server.mechanical = mechanical
    server.active = None
    server.version += 1
    server.project = dict(
        name=root.name,
        files=list(files),
        mechanical=bool(mechanical),
        version=server.version,
    )
    return server.project


def _stamp(path):
    stat = path.stat()
    return (
        path,
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


def _revision(server, source):
    mechanical = server.mechanical if source.startswith("DDS/") else None
    return (
        _stamp(server.files[source]),
        _stamp(mechanical) if mechanical else None,
        _stamp(server.config),
        inspection_defaults(source),
    )


def _open(server, source: str) -> dict:
    revision = _revision(server, source)
    if server.active and revision == server.revision:
        return server.description
    doc = revision[-1]
    acquisition = server.indices.get(revision[0])
    if acquisition is None:
        acquisition = UltrasonicData.open(server.files[source])
    channels = {c.name: c for c in acquisition.select_channels(None)}
    if not channels or not all(c.record_count for c in channels.values()):
        raise ValueError("Acquisizione senza tracce")
    experiment = None
    status = "Solo ultrasuoni"
    if revision[1]:
        settings = json.loads(server.config.read_text())
        timing = resolve_timing(server.files[source], {}, document=settings)
        experiment, status = _synchronize(acquisition, server, timing, revision[1])
    if _revision(server, source) != revision:
        raise ValueError("Dati modificati durante il caricamento")
    if len(server.indices) >= 2 and revision[0] not in server.indices:
        server.indices.pop(next(iter(server.indices)))
    server.indices[revision[0]] = acquisition
    server.active = (source, channels, experiment)
    server.revision = revision
    defaults = (
        doc["processing"]
        | doc["plots"]
        | {"windows_us": doc["selection"]["windows_us"]}
    )
    server.description = dict(
        source=source, channels=list(channels), status=status, defaults=defaults
    )
    return server.description


def _synchronize(acquisition, server, timing, stamp):
    if not timing:
        return None, "Solo ultrasuoni · configurazione temporale assente"
    if len(acquisition.select_channels(None)) > 1 and not timing.get("offsets_s"):
        return None, "Solo ultrasuoni · offset del multiplexer assenti"
    try:
        if server.series is None or server.series[0] != stamp:
            server.series = (stamp, MechanicalData.open(server.mechanical))
        experiment = ExperimentalData(acquisition, server.series[1])
        experiment.synchronize(timing)
    except (OSError, ValueError, KeyError) as error:
        return None, f"Solo ultrasuoni · {error}"
    return experiment, "Sincronizzazione affine · offset configurati (ipotesi)"


def _overview(
    channel: UltrasonicData,
    experiment: ExperimentalData | None,
    cache: Path,
    width: int,
    height: int,
) -> dict:
    """Subsample recorded amplitudes on a bounded display grid."""
    count = channel.record_count
    axis = channel.metadata["time_ax_waveform"]
    rows, samples = display_indices(count, len(axis), width, height)
    selection = RecordSelection("s", cache, 64, 64, tuple(rows.tolist()))
    with channel.select_waveforms(selection) as view:
        result = dict(
            map=view.waveform_data[:, samples].tolist(),
            count=count,
            time_us=axis[[0, -1]].tolist(),
        )
    if experiment is not None:
        times = experiment.associations[channel.name].uw_time_s
        bounds = times.iloc[[0, -1]].tolist()
        mech = experiment.mechanical.mech_data
        result.update(
            emission_s=bounds,
            stress=stress_series(mech, bounds, len(rows)),
            diagnostics=experiment.diagnostics,
        )
    return result


def _record(
    channel: UltrasonicData,
    experiment: ExperimentalData | None,
    cache: Path,
    index: int,
    cut: str | None = None,
) -> dict:
    """Read one original trace and its associated native observations."""
    if not 0 <= index < channel.record_count:
        raise ValueError("Record outside acquisition")
    with channel.select_waveforms(RecordSelection("s", cache, 1, 64, (index,))) as view:
        result = {"samples": view.waveform_data[0].tolist()}
        if cut:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = evaluate_snr(
                    view.metadata["time_ax_waveform"], view.waveform_data[0], float(cut)
                )
            result["snr"] = float(ratio) if np.isfinite(ratio) else None
    if experiment is not None:
        row = experiment.associations[channel.name].iloc[index].drop("source_file")
        result["association"] = json.loads(row.to_json(double_precision=15))
    return result


MAPS = {"ampmap", "specmap", "dist", "changes", "amplitude_changes", "change_spectra"}
SPECTRA = {
    "compare",
    "spectra",
    "sdiff",
    "dspec",
    "specmap",
    "dist",
    "amplitude_changes",
    "change_spectra",
}


def _product(channel, cache, source, query, experiment=None):
    controls = json.loads(query["controls"])
    config = live_options(inspection_defaults(source), channel.name, controls)
    view = query["view"]
    pair = np.array([int(query["a"]), int(query["b"])])
    if view in {"full", "direct", "spectra"} and query.get("second") != "1":
        pair = pair[:1]
    lo, hi = int(query["lo"]), int(query["hi"])
    if not 0 <= lo <= hi < channel.record_count or np.any(
        (pair < 0) | (pair >= channel.record_count)
    ):
        raise ValueError("Invalid acquisition indices")
    ids = tuple(range(lo, hi + 1)) if view in MAPS else tuple(np.unique(pair).tolist())
    if view == "overlay":
        count = min(hi - lo + 1, config.options["number_of_overlay_waveforms"])
        ids = tuple(np.linspace(lo, hi, count, dtype=int).tolist())
    opts = config.options
    records = RecordSelection(
        opts["acquisition_time_unit"],
        cache,
        opts["processing_memory_mb"],
        opts["processing_block_rows"],
        ids,
    )
    with channel.select_waveforms(records) as raw:
        if experiment is not None:
            raw.metadata.update(
                time_ax_acquisition=experiment.associations[
                    channel.name
                ].uw_time_s.to_numpy()[raw.record_ids],
                synchronized=True,
            )
        filtered = raw.filtered(config.filter)
        if view != "full":
            window = config.direct_arrival.for_channel(channel.name)
            raw = raw.window(window)
            filtered = filtered.window(window)
        if view in SPECTRA:
            filtered.compute_spectrum(config.spectrum)
        if view == "spectra":
            raw.compute_spectrum(config.spectrum)
        fig = inspection_figure(raw, filtered, pair, config, query)
        return figure_output(fig, query, cache)


class InspectionRequest(BaseHTTPRequestHandler):
    """Serve static views and bounded data from the current local inventory."""

    def do_GET(self) -> None:
        """Serve the application and read the active acquisition."""
        url = urlsplit(self.path)
        asset = url.path[1:] or "app.html"
        if asset in STATIC:
            self.respond((ASSETS / asset).read_bytes(), mimetypes.guess_type(asset)[0])
            return
        self.api(url.path, dict(parse_qsl(url.query)))

    def do_POST(self) -> None:
        """Restrict project and acquisition changes to the local UI."""
        url = urlsplit(self.path)
        if self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}":
            self.send_error(403)
            return
        self.api(url.path, dict(parse_qsl(url.query)), True)

    def api(self, path: str, query: dict, write: bool = False) -> None:
        """Serialize state transitions and return plain errors to the interface."""
        try:
            with self.server.lock:
                result = self.data(path, query, write)
                body = json.dumps(result, allow_nan=False).encode()
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            self.respond(str(error).encode(), "text/plain", 400)
            return
        self.respond(body, "application/json")

    def data(self, path: str, q: dict, write: bool) -> dict:
        """Reject stale requests and paths outside the inventory."""
        server = self.server
        if self.headers.get("Host") != f"127.0.0.1:{server.server_port}":
            raise ValueError("Invalid host")
        if write and path == "/choose":
            directory = choose_directory()
            return _project(server, Path(directory)) if directory else {}
        if path == "/project":
            return server.project
        if int(q["version"]) != server.version:
            raise ValueError("Progetto cambiato")
        if write and path == "/open":
            return _open(server, q["source"])
        if not server.active or q["source"] != server.active[0]:
            raise ValueError("Acquisizione cambiata")
        if server.revision != _revision(server, q["source"]):
            raise ValueError(
                "Sorgente o configurazione cambiata: riaprire l’acquisizione"
            )
        return _channel_data(server, path, q)

    def respond(self, content: bytes, mime: str, status: int = 200) -> None:
        """Avoid retaining obsolete plots in the browser cache."""
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def _channel_data(server, path, q):
    _, channels, experiment = server.active
    channel = channels[q["channel"]]
    with TemporaryDirectory(prefix="lab-uw-") as cache:
        if path == "/product":
            return _product(channel, Path(cache), q["source"], q, experiment)
        if path == "/overview":
            key = (channel.name, int(q["width"]), int(q["height"]))
            cached = server.overviews.get(key)
            if cached and cached[0] == server.revision:
                return cached[1]
            data = _overview(channel, experiment, Path(cache), key[1], key[2])
            if len(server.overviews) >= 2:
                server.overviews.pop(next(iter(server.overviews)))
            server.overviews[key] = (server.revision, data)
            return data
        if path == "/picks":
            picks = ArrivalPicks(Path("arrival.json"), tuple(json.loads(q["times"])))
            picks.save(Path(cache))
            return {
                "data": base64.b64encode(
                    (Path(cache) / picks.relative_path).read_bytes()
                ).decode()
            }
        if path == "/record":
            return _record(channel, experiment, Path(cache), int(q["id"]), q.get("cut"))
    raise ValueError("Unknown request")


def main(argv: list[str] | None = None) -> None:
    """Start one local application with an optional initial directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/inspection/dds_project.json"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    options = parser.parse_args(argv)
    configure_backend(False)
    with ThreadingHTTPServer(("127.0.0.1", options.port), InspectionRequest) as server:
        server.config = options.config.resolve()
        server.lock = Lock()
        server.project = {}
        server.files = {}
        server.active = None
        server.version = 0
        if options.project:
            _project(server, options.project.resolve())
        url = f"http://127.0.0.1:{server.server_port}"
        print(url, flush=True)
        if not options.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
