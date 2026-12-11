def classFactory(iface):
    from .plugin import FastGCPlugin
    return FastGCPlugin(iface)
