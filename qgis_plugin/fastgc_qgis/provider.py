from pathlib import Path

from qgis.core import QgsProcessingProvider
from qgis.PyQt.QtGui import QIcon

from .algorithms import make_algorithms


class FastGCProvider(QgsProcessingProvider):
    def id(self): return "fastgc"
    def name(self): return "FAST-GC"
    def longName(self): return "FAST-GC LiDAR ground classification and derived products"
    def icon(self): return QIcon(str(Path(__file__).with_name("icon.png")))
    def loadAlgorithms(self):
        for a in make_algorithms():
            self.addAlgorithm(a)
