"""Helpers that hide QGIS 3 (Qt5) / QGIS 4 (Qt6) API differences.

QGIS 4 moved many enums to the ``Qgis`` class and removed old aliases, so each lookup tries the QGIS 4
name first and then the QGIS 3 names.
"""
import importlib


def _lookup(path: str):
    mod = importlib.import_module("qgis.core")
    obj = mod
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def first(*paths: str):
    err = None
    for p in paths:
        try:
            return _lookup(p)
        except AttributeError as e:
            err = e
    raise AttributeError(f"None of {paths} exists in this QGIS: {err}")


def flag_advanced():
    return first("Qgis.ProcessingParameterFlag.Advanced", "QgsProcessingParameterDefinition.Flag.FlagAdvanced",
                 "QgsProcessingParameterDefinition.FlagAdvanced")


def file_behavior(kind: str):          # "File" | "Folder"
    return first(f"Qgis.ProcessingFileParameterBehavior.{kind}", f"QgsProcessingParameterFile.Behavior.{kind}",
                 f"QgsProcessingParameterFile.{kind}")


def number_type(kind: str):            # "Integer" | "Double"
    return first(f"Qgis.ProcessingNumberParameterType.{kind}", f"QgsProcessingParameterNumber.Type.{kind}",
                 f"QgsProcessingParameterNumber.{kind}")
