"""Use the desktop's directory dialog through the system GIO bindings."""

import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit


def choose_directory() -> str:
    """Return a local directory, or an empty string on cancellation."""
    try:
        # GIO is supplied by the GNOME system interpreter outside Poetry.
        return subprocess.check_output(
            [
                "/usr/bin/python3",
                "-c",
                "from lab_uw.visualization.desktop import portal; print(portal())",
            ],
            cwd=Path(__file__).resolve().parents[2],
            text=True,
        ).removesuffix("\n")
    except (FileNotFoundError, subprocess.CalledProcessError):
        dialog = subprocess.run(
            ["zenity", "--file-selection", "--directory", "--title=Seleziona progetto"],
            capture_output=True,
            text=True,
            check=False,
        )
        if dialog.returncode == 1:
            return ""
        if dialog.returncode:
            raise OSError(dialog.stderr)
        return dialog.stdout.removesuffix("\n")


def portal() -> str:
    """Receive the asynchronous FileChooser response on the requesting bus."""
    from gi.repository import Gio, GLib

    bus = Gio.bus_get_sync(Gio.BusType.SESSION)
    name = "org.freedesktop.portal.Desktop"
    token = "lab_uw"
    sender = bus.get_unique_name()[1:].replace(".", "_")
    path = f"/org/freedesktop/portal/desktop/request/{sender}/{token}"
    loop = GLib.MainLoop()
    response = []
    subscription = bus.signal_subscribe(
        name,
        "org.freedesktop.portal.Request",
        "Response",
        path,
        None,
        Gio.DBusSignalFlags.NONE,
        _receive,
        (loop, response),
    )
    options = {
        "handle_token": GLib.Variant("s", token),
        "directory": GLib.Variant("b", True),
        "multiple": GLib.Variant("b", False),
    }
    bus.call_sync(
        name,
        "/org/freedesktop/portal/desktop",
        "org.freedesktop.portal.FileChooser",
        "OpenFile",
        GLib.Variant("(ssa{sv})", ("", "Seleziona progetto", options)),
        None,
        Gio.DBusCallFlags.NONE,
        10000,
        None,
    )
    loop.run()
    bus.signal_unsubscribe(subscription)
    code, results = response
    if code == 1:
        return ""
    if code:
        raise OSError("Desktop portal unavailable")
    uri = urlsplit(results["uris"][0])
    if uri.scheme != "file" or uri.netloc:
        raise ValueError("Select a local directory")
    return unquote(uri.path)


def _receive(connection, sender, path, interface, signal, parameters, state):
    loop, response = state
    response.extend(parameters.unpack())
    loop.quit()
