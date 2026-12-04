"""The programs that exist as patches, and the tape alphabet each one uses."""
from programs import adder, hanoi, rule110
from tape import make_program

SCRIPTS_A = ["HANGUL", "GEORGIAN", "ARMENIAN", "HEBREW", "THAI", "ETHIOPIC", "TAMIL", "DEVANAGARI", "ARABIC", "GREEK", "CYRILLIC"]
SCRIPTS_B = [s if s != "ETHIOPIC" else "BENGALI" for s in SCRIPTS_A]


def programs():
    """name -> Program. hanoi uses the first ten letters of each script; the other two share a second set."""
    return {"hanoi": make_program("tower of hanoi", hanoi, SCRIPTS_A, 0),
            "rule110": make_program("rule 110", rule110, SCRIPTS_B, 10),
            "adder": make_program("binary adder", adder, SCRIPTS_B, 10)}
