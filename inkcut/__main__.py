import sys

from PySide6.QtWidgets import QApplication

from .desktop import Studio


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = Studio()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
