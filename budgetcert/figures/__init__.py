
# Embed TrueType (Type 42) fonts in PDF/PS output instead of Type 3 bitmaps (submission requirement).
import matplotlib as _mpl
_mpl.rcParams["pdf.fonttype"] = 42
_mpl.rcParams["ps.fonttype"] = 42
