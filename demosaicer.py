"""
demosaicer.py version 1.0 -- Demosaicer.java for Python (PySide6).

Raw camera files (Sony ARW, arw_reader.py; DNG, dng_reader.py) into 16-bit
PNGs (arw_demosaic.convert, dng_demosaic.convert), in windows or from the
command line, one file or a folder of them. The PNGs are the Java
version's, byte for byte.

In windows: python3 demosaicer.py [file.ARW | file.dng]. A raw file chosen
(or named) is read and shown in a window of its own, upright, in sRGB with
the camera's white balance. File > Save... asks which values to write (the
camera's colours as they are, white-balanced, sRGB, or sRGB in 8 bits), whether to turn the
image upright (as the camera says it was held), and where, then writes the
PNG; File > Open... opens another file in another window; File > Convert
Folder... converts every ARW and DNG in a folder (the same questions, and a
destination folder for the PNGs, made if it isn't there), in a window of
its own that shows how far it has got. What's done is shown in the
windows' titles and printed.

From the command line: python3 demosaicer.py in out [--white-balance |
--srgb | --srgb8] [--as-stored]. in is a raw file or a folder of them, out the PNG to
write or a folder for the PNGs (made if it isn't there). By default the
camera's own linear colours, turned upright; --white-balance also applies
the camera's white balance; --srgb gives standard sRGB, and --srgb8 the
same in 8 bits (as a JPEG holds); --as-stored leaves
the image as the sensor recorded it.

A folder's PNGs are named after the raw files: name.png, name_wb.png
(white-balanced), name_srgb.png or name_srgb8.png.
"""

import os
import re
import sys
import threading
import time

import numpy as np

import arw_demosaic as ad
import arw_reader
import dng_demosaic
import dng_reader
from arw_demosaic import CAMERA, WHITE_BALANCED, SRGB, SRGB8, OUTPUT_NAMES


# ------------------------------------------------------------------ raw files

class RawFile:
    """A raw file as read: an ARW or a DNG, with what the windows need of either."""

    def __init__(self, path, arw, dng):
        self.path = path
        self.arw = arw   # one of these
        self.dng = dng

    @staticmethod
    def is_raw(name):
        """Whether a file's name says it's a raw file this reads."""
        return name.lower().endswith((".arw", ".dng"))

    @staticmethod
    def read(path):
        """Reads a raw file: a DNG by its name, anything else as an ARW."""
        if path.lower().endswith(".dng"):
            return RawFile(path, None, dng_reader.read(path))
        return RawFile(path, arw_reader.read(path), None)

    def model(self):
        return self.arw.model if self.arw is not None else (self.dng.make + " " + self.dng.model).strip()

    def white_balance(self):
        return self.arw.white_balance if self.arw is not None else self.dng.white_balance

    def orientation(self):
        return self.arw.orientation if self.arw is not None else self.dng.orientation

    def width(self):
        return self.arw.crop_width if self.arw is not None else self.dng.crop_width

    def height(self):
        return self.arw.crop_height if self.arw is not None else self.dng.crop_height

    def srgb_from_camera(self):
        """The matrix from white-balanced camera colours to linear sRGB, or None if there's none."""
        if self.arw is not None:
            return ad.srgb_from_camera(self.arw.model)
        if self.dng.camera_from_xyz is None:
            return None
        return ad.srgb_from_camera_matrix(self.dng.camera_from_xyz)

    def about(self):
        """What it is, in a few words."""
        kind = "ARW" if self.arw is not None else "DNG, colour mosaic" if self.dng.is_mosaic() else "DNG, linear raw"
        sideways = ad.turns_sideways(self.orientation())
        return "%s (%s), %d x %d%s" % (self.model(), kind, self.height() if sideways else self.width(),
                                       self.width() if sideways else self.height(),
                                       " upright" if self.orientation() != 1 else "")

    def convert(self, png, which, turn):
        """Writes the PNG (arw_demosaic.convert or dng_demosaic.convert)."""
        if self.arw is not None:
            return ad.convert(self.arw, png, which, turn)
        return dng_demosaic.convert(self.dng, png, which, turn)

    def preview(self):
        """
        The preview: sRGB with the camera's white balance, cut to 8 bits,
        upright (the camera's own colours with the sRGB curve if there's no
        colour matrix), as a height x width x 3 uint8 array.
        """
        matrix = self.srgb_from_camera()
        if matrix is None:
            matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        if self.arw is not None:
            rgb = ad.demosaic(self.arw, self.arw.white_balance, matrix)
        else:
            rgb = dng_demosaic.demosaic(self.dng, self.dng.white_balance, matrix)
        rgb = ad.orient(rgb, self.orientation())
        return np.ascontiguousarray(np.stack([(p >> 8).astype(np.uint8) for p in rgb], axis=2))


def png_name(raw_path, which):
    """The PNG's name for a raw file: name.png, name_wb.png, name_srgb.png or name_srgb8.png."""
    base = re.sub(r"(?i)\.(arw|dng)$", "", os.path.basename(raw_path), count=1)
    return base + ("_srgb8" if which == SRGB8 else "_srgb" if which == SRGB else "_wb" if which == WHITE_BALANCED else "") + ".png"


def reason(e, path):
    """Why a file failed, without its path again at the front (the readers' messages start with it)."""
    m = str(e) or repr(e)
    return m[len(path) + 2:] if m.startswith(path + ": ") else m


def raw_files(folder):
    """The raw files in a folder (not its subfolders), by name."""
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    files = [os.path.join(folder, n) for n in names
             if RawFile.is_raw(n) and os.path.isfile(os.path.join(folder, n))]
    return sorted(files, key=lambda f: os.path.basename(f).lower())


# --------------------------------------------------------------- command line

def command_line(args):
    which = CAMERA
    turn = True
    for option in args[2:]:
        if option == "--white-balance":
            which = WHITE_BALANCED
        elif option == "--srgb":
            which = SRGB
        elif option == "--srgb8":
            which = SRGB8
        elif option == "--as-stored":
            turn = False
        else:
            print("Unknown option " + option)
            print("Usage: python3 demosaicer.py [file]   (in windows)")
            print("       python3 demosaicer.py in out [--white-balance | --srgb | --srgb8] [--as-stored]")
            return 1
    source, out = args[0], args[1]
    if os.path.isdir(source):
        files = raw_files(source)
        if not files:
            print("No ARW or DNG files in " + source)
            return 1
        if not os.path.isdir(out):
            try:
                os.makedirs(out)
            except OSError:
                print("Can't make the folder " + out)
                return 1
    else:
        files = [source]
    failed = 0
    for f in files:
        png = os.path.join(out, png_name(f, which)) if os.path.isdir(out) else out
        try:
            start = time.perf_counter()
            done = RawFile.read(f).convert(png, which, turn)
            print("%s (%.1f s)" % (done, time.perf_counter() - start))
        except (IOError, OSError, ValueError, MemoryError) as e:
            print(f + ": " + reason(e, f))
            failed += 1
    if len(files) > 1:
        print("%d of %d converted" % (len(files) - failed, len(files)))
    return 0 if failed == 0 else 1


# -------------------------------------------------------------------- windows

# The last choices, for the next time.
_output = CAMERA
_upright = True
# The windows open (Qt closes a window nobody holds), and the files being read.
_windows = []
_reading = 0


def _keep(window):
    _windows.append(window)

    def gone(*_):
        if window in _windows:
            _windows.remove(window)
        _quit_if_done()

    window.destroyed.connect(gone)


def _quit_if_done():
    """Ends the program when no window is open and no file is being read."""
    from PySide6.QtWidgets import QApplication
    if not _windows and _reading == 0 and QApplication.instance() is not None:
        QApplication.instance().quit()


def _alive(parent):
    """parent if its window is still open, else None (for a dialog's parent)."""
    return parent if parent is not None and parent in _windows else None


def launcher():
    """The first window, with nothing open yet: open a file, or convert a folder."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton

    frame = QWidget()
    frame.setWindowTitle("Demosaicer")
    frame.setAttribute(Qt.WA_DeleteOnClose)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 16, 16, 16)
    layout.addWidget(QLabel("Raw camera files (Sony ARW, DNG) into 16-bit PNGs."))
    layout.addWidget(QLabel(" "))
    buttons = QHBoxLayout()
    open_button = QPushButton("Open a Raw File...")
    folder_button = QPushButton("Convert a Folder...")

    def opened():
        if choose_and_open(frame):
            frame.close()

    def folder():
        if convert_folder(frame):
            frame.close()

    open_button.clicked.connect(opened)
    folder_button.clicked.connect(folder)
    buttons.addWidget(open_button)
    buttons.addWidget(folder_button)
    layout.addLayout(buttons)
    _keep(frame)
    frame.show()


def choose_and_open(parent):
    """Asks for a raw file and opens it; returns whether one was chosen."""
    from PySide6.QtWidgets import QFileDialog
    path, _ = QFileDialog.getOpenFileName(parent, "Open a raw camera file (ARW or DNG)", "",
                                          "Raw files (*.arw *.ARW *.dng *.DNG);;All files (*)")
    if not path:
        return False
    open_file(path, parent)
    return True


def open_file(path, parent):
    """Reads a raw file in the background, then shows it in a window of its own."""
    global _reading
    import viewer_support as vs
    print("Reading " + path + "...")
    start = time.perf_counter()
    _reading += 1

    def job():
        read = RawFile.read(path)
        return read, read.preview()

    def done(result, error):
        global _reading
        _reading -= 1
        if error is not None:
            vs.show_error(_alive(parent), os.path.basename(path) + ": " + reason(error, path))
            if not _windows:
                launcher()   # (nothing else is open: start again)
            return
        read, preview = result
        Demosaicer(read, preview, time.perf_counter() - start)

    vs.run_in_background(job, done)


class Demosaicer:
    """A raw file's window: its preview, with File > Save... to write a PNG."""

    def __init__(self, raw, preview, seconds):
        import viewer_support as vs
        from PySide6.QtGui import QAction, QKeySequence

        self.raw = raw
        self.busy = False
        height, width = preview.shape[:2]
        self.view = vs.ImageWindow("Demosaicer  " + raw.path, width, height)
        menu = self.view.menuBar().addMenu("File")
        open_action = QAction("Open...", self.view, shortcut=QKeySequence("Ctrl+O"))
        open_action.triggered.connect(lambda: choose_and_open(self.view))
        save_action = QAction("Save...", self.view, shortcut=QKeySequence("Ctrl+S"))
        save_action.triggered.connect(self.save)
        folder_action = QAction("Convert Folder...", self.view)
        folder_action.triggered.connect(lambda: convert_folder(self.view))
        menu.addAction(open_action)
        menu.addAction(save_action)
        menu.addSeparator()
        menu.addAction(folder_action)
        self.view.make_view_menu()
        self.view.set_image(preview)
        self.view.show_window()
        self.view.demosaicer = self   # (the window holds this)
        _keep(self.view)
        wb = raw.white_balance()
        about = "%s, white balance %s; read in %.1f s" % (
            raw.about(), "red %.3f blue %.3f" % (wb[0], wb[2]) if wb is not None else "none", seconds)
        print(os.path.basename(raw.path) + ": " + about)
        self.view.set_status(about + ". File > Save... writes a PNG")

    def save(self):
        if not self.busy and ask_options(self.view, "Save a 16-bit PNG", self.raw, "Save..."):
            self.choose_file_and_save()

    def choose_file_and_save(self):
        """Asks where to write the PNG, then writes it in the background."""
        import viewer_support as vs
        from PySide6.QtWidgets import QFileDialog
        folder = os.path.dirname(os.path.abspath(self.raw.path))
        path, _ = QFileDialog.getSaveFileName(self.view, "Save the 16-bit PNG",
                                              os.path.join(folder, png_name(self.raw.path, _output)),
                                              "PNG images (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        name = os.path.basename(path)
        self.busy = True
        which, turn = _output, _upright
        self.view.set_status("writing " + name + "...")
        start = time.perf_counter()

        def done(result, error):
            self.busy = False
            if error is not None:
                self.view.set_status("nothing saved")
                vs.show_error(self.view, "Couldn't save %s: %s" % (name, error))
                return
            message = "Saved %s (%.1f s)" % (result, time.perf_counter() - start)
            print(message)
            self.view.set_status(message)

        vs.run_in_background(lambda: self.raw.convert(path, which, turn), done)


def ask_options(parent, title, raw, go):
    """
    Asks which values to write and whether to turn the image upright (for
    one file, raw; for a folder, None). Returns False if cancelled.
    """
    global _output, _upright
    from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QRadioButton, QButtonGroup,
                                   QCheckBox, QPushButton)

    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(12, 12, 12, 12)
    layout.addWidget(QLabel("The values to write:"))
    group = QButtonGroup(dialog)
    choice = []
    for i in range(len(OUTPUT_NAMES)):
        button = QRadioButton(OUTPUT_NAMES[i])
        button.setChecked(_output == i)
        group.addButton(button, i)
        layout.addWidget(button)
        choice.append(button)
    if raw is not None:
        # What this file has: a white balance, a colour matrix.
        if raw.white_balance() is None:
            choice[WHITE_BALANCED].setEnabled(False)
            choice[SRGB].setEnabled(False)
            choice[SRGB8].setEnabled(False)
        if raw.srgb_from_camera() is None:
            choice[SRGB].setEnabled(False)
            choice[SRGB8].setEnabled(False)
        if not choice[_output].isEnabled():
            choice[CAMERA].setChecked(True)
    layout.addWidget(QLabel(" "))
    turn = QCheckBox("Turn upright (as the camera says it was held)")
    turn.setChecked(_upright)
    if raw is not None and raw.orientation() == 1:
        turn.setText("Turn upright (this file is already)")
        turn.setEnabled(False)
    layout.addWidget(turn)
    layout.addWidget(QLabel(" "))
    layout.addWidget(QLabel("Camera colours compress best; the PNG's colour profile shows them right\n"
                            "in colour-managed programs such as Photoshop."))
    if raw is None:
        layout.addWidget(QLabel("Files without what's chosen (a white balance, a colour matrix) are skipped."))
    layout.addWidget(QLabel(" "))
    buttons = QHBoxLayout()
    ok = QPushButton(go)
    cancel = QPushButton("Cancel")
    ok.setDefault(True)
    ok.clicked.connect(dialog.accept)
    cancel.clicked.connect(dialog.reject)
    buttons.addStretch(1)
    buttons.addWidget(ok)
    buttons.addWidget(cancel)
    buttons.addStretch(1)
    layout.addLayout(buttons)
    if dialog.exec() != QDialog.Accepted:   # (Escape cancels)
        return False
    _output = group.checkedId()
    if turn.isEnabled():
        _upright = turn.isChecked()
    return True


def choose_folder(parent, title, accept, start, make_missing=False):
    """
    A folder chosen in Qt's own dialog, with `accept` on its button; "" if
    cancelled. With make_missing, a folder typed in that isn't there is
    made (Qt's dialog would refuse it).
    """
    import viewer_support as vs
    from PySide6.QtWidgets import QFileDialog, QLineEdit

    class Chooser(QFileDialog):
        def accept(self):
            if make_missing:
                edit = self.findChild(QLineEdit, "fileNameEdit")
                typed = edit.text().strip().strip('"') if edit is not None else ""
                if typed:
                    folder = os.path.join(self.directory().absolutePath(), os.path.expanduser(typed))
                    if not os.path.exists(folder):
                        try:
                            os.makedirs(folder)
                        except OSError:
                            vs.show_error(self, "Can't make the folder " + folder)
                            return
            super().accept()

    chooser = Chooser(parent, title, start)
    chooser.setFileMode(QFileDialog.Directory)
    chooser.setOption(QFileDialog.ShowDirsOnly, True)
    chooser.setOption(QFileDialog.DontUseNativeDialog, True)   # (so the button says `accept`)
    chooser.setLabelText(QFileDialog.Accept, accept)
    if not chooser.exec():
        return ""
    chosen = chooser.selectedFiles()
    return chosen[0] if chosen else ""


def convert_folder(parent):
    """
    Asks for a folder of raw files, what to write and where, then converts
    them in a window of their own. Returns whether it started.
    """
    import viewer_support as vs
    from PySide6.QtWidgets import QMessageBox
    source = choose_folder(parent, "The folder of raw files (ARW, DNG) to convert", "Open", "")
    if not source:
        return False
    files = raw_files(source)
    if not files:
        vs.show_error(parent, "No ARW or DNG files in " + source)
        return False
    if not ask_options(parent, "Convert %d raw files to 16-bit PNGs" % len(files), None, "Destination Folder..."):
        return False
    out = choose_folder(parent, "The folder for the PNGs", "Destination Folder", source, make_missing=True)
    if not out:
        return False
    if os.path.exists(out) and not os.path.isdir(out):
        vs.show_error(parent, out + " is a file, not a folder")
        return False
    if not os.path.exists(out):
        try:
            os.makedirs(out)
        except OSError:
            vs.show_error(parent, "Can't make the folder " + out)
            return False
    which = _output
    existing = sum(1 for f in files if os.path.exists(os.path.join(out, png_name(f, which))))
    if existing > 0 and QMessageBox.question(parent, "Convert Folder",
                                             "%d of the PNGs are there already. Replace them?" % existing,
                                             QMessageBox.Ok | QMessageBox.Cancel) != QMessageBox.Ok:
        return False
    FolderConverter(source, out, files, which, _upright).start()
    return True


class FolderConverter:
    """A folder's conversion, in a window that shows how far it has got."""

    def __init__(self, source, out, files, which, turn):
        from PySide6.QtCore import QObject, Qt, Signal
        from PySide6.QtGui import QFont
        from PySide6.QtWidgets import QMainWindow, QPlainTextEdit

        class Relay(QObject):
            line = Signal(str)
            status = Signal(str)

        self.source, self.out, self.files, self.which, self.turn = source, out, files, which, turn
        self.window = QMainWindow()
        self.window.setAttribute(Qt.WA_DeleteOnClose)
        self.title = "Demosaicer  converting " + source
        self.window.setWindowTitle(self.title)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setFont(QFont("Monospace", 10))
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.window.setCentralWidget(self.text)
        self.window.resize(900, 420)
        self.relay = Relay()
        self.relay.line.connect(self.text.appendPlainText, Qt.QueuedConnection)
        self.relay.status.connect(lambda s: self.window.setWindowTitle("%s  [%s]" % (self.title, s)),
                                  Qt.QueuedConnection)
        self.window.converter = self   # (the window holds this)
        _keep(self.window)
        self.text.appendPlainText("From " + source)
        self.text.appendPlainText("To   " + out + ": " + OUTPUT_NAMES[which].lower()
                                  + (", upright" if turn else ", as stored"))
        self.text.appendPlainText("")
        self.window.show()

    def start(self):
        threading.Thread(target=self.run, name="convert folder", daemon=True).start()

    def run(self):
        done = failed = 0
        begin = time.perf_counter()
        for number, f in enumerate(self.files, 1):
            self.relay.status.emit("converting %d of %d: %s" % (number, len(self.files), os.path.basename(f)))
            try:
                start = time.perf_counter()
                png = os.path.join(self.out, png_name(f, self.which))
                what = RawFile.read(f).convert(png, self.which, self.turn)
                line = "%s -> %s (%.1f s)" % (os.path.basename(f), os.path.basename(what), time.perf_counter() - start)
                done += 1
            except (IOError, OSError, ValueError, MemoryError) as e:
                line = os.path.basename(f) + ": not converted, " + reason(e, f)
                failed += 1
            print(line)
            self.relay.line.emit(line)
        summary = "%d of %d converted%s in %.0f s" % (done, len(self.files), " (%d not)" % failed if failed else "",
                                                     time.perf_counter() - begin)
        print(summary)
        self.relay.line.emit("")
        self.relay.line.emit(summary)
        self.relay.status.emit(summary)


def main():
    if len(sys.argv) >= 3:
        sys.exit(command_line(sys.argv[1:]))
    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)   # (a file may still be being read: _quit_if_done ends it)
    if len(sys.argv) == 2:
        open_file(sys.argv[1], None)
    else:
        launcher()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
