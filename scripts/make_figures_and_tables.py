"""Draw all figures and write all supplementary tables from results/ and models/.

    python scripts/make_figures_and_tables.py OUTPUT_FOLDER
"""
import sys
from pathlib import Path

from chromoloc import figures, tables

out = Path(sys.argv[1])
figures.draw_all(out/'figures')
tables.write_all(out/'tables')
