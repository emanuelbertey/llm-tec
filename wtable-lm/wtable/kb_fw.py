"""Deterministic Knowledge-Base generator and WSP rule compiler for FineWeb-Edu.

Produces:
  1. ``world_facts_fw.txt`` (>= 2,500 structured ``PHRASE:`` + ``PAIR:`` rules across
     science, geography, history, math, computing, and astronomy).
  2. ``custom_edits_fw.txt`` & ``custom_edits_spec.json`` (30 counterfactual /
     novel fact injections with canonical, paraphrase, and locality probes).
  3. Exact BPE rule compilation into ``wsp_phrase`` and ``wsp_fact`` entries,
     including multi-token target chaining and token-rarity concept selection.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from hash_ops import (
    CHAN_WSP_FACT,
    CHAN_WSP_PHRASE,
    encode_count_u8_scalar,
    encode_prob_u8_scalar,
    hash_pack4_np,
    hash_seq_list_scalar,
)


EncodeFn = Callable[[str], list[int]]


@dataclass
class CompiledRule:
    """Single compiled table entry for ``wsp_phrase`` or ``wsp_fact``."""

    channel: str  # "phrase" or "fact"
    key_hash: int  # uint64 stored as Python int
    target_tok: int
    cnt_q: int
    val_q: int
    is_delete: bool = False


# ---------------------------------------------------------------------------
# Curated encyclopedic fact datasets (>= 2,500 generated PHRASE + PAIR rules)
# ---------------------------------------------------------------------------

# (Country, Capital, Currency, Language, Continent)
_COUNTRIES = [
    ("France", "Paris", "Euro", "French", "Europe"),
    ("Germany", "Berlin", "Euro", "German", "Europe"),
    ("Italy", "Rome", "Euro", "Italian", "Europe"),
    ("Spain", "Madrid", "Euro", "Spanish", "Europe"),
    ("Portugal", "Lisbon", "Euro", "Portuguese", "Europe"),
    ("Netherlands", "Amsterdam", "Euro", "Dutch", "Europe"),
    ("Belgium", "Brussels", "Euro", "Dutch", "Europe"),
    ("Austria", "Vienna", "Euro", "German", "Europe"),
    ("Switzerland", "Bern", "Franc", "German", "Europe"),
    ("Poland", "Warsaw", "Zloty", "Polish", "Europe"),
    ("Czechia", "Prague", "Koruna", "Czech", "Europe"),
    ("Hungary", "Budapest", "Forint", "Hungarian", "Europe"),
    ("Romania", "Bucharest", "Leu", "Romanian", "Europe"),
    ("Greece", "Athens", "Euro", "Greek", "Europe"),
    ("Sweden", "Stockholm", "Krona", "Swedish", "Europe"),
    ("Norway", "Oslo", "Krone", "Norwegian", "Europe"),
    ("Denmark", "Copenhagen", "Krone", "Danish", "Europe"),
    ("Finland", "Helsinki", "Euro", "Finnish", "Europe"),
    ("Ireland", "Dublin", "Euro", "English", "Europe"),
    ("Iceland", "Reykjavik", "Krona", "Icelandic", "Europe"),
    ("Ukraine", "Kyiv", "Hryvnia", "Ukrainian", "Europe"),
    ("Turkey", "Ankara", "Lira", "Turkish", "Asia"),
    ("Russia", "Moscow", "Ruble", "Russian", "Europe"),
    ("Japan", "Tokyo", "Yen", "Japanese", "Asia"),
    ("South Korea", "Seoul", "Won", "Korean", "Asia"),
    ("China", "Beijing", "Yuan", "Mandarin", "Asia"),
    ("India", "New Delhi", "Rupee", "Hindi", "Asia"),
    ("Indonesia", "Jakarta", "Rupiah", "Indonesian", "Asia"),
    ("Thailand", "Bangkok", "Baht", "Thai", "Asia"),
    ("Vietnam", "Hanoi", "Dong", "Vietnamese", "Asia"),
    ("Philippines", "Manila", "Peso", "Filipino", "Asia"),
    ("Malaysia", "Kuala Lumpur", "Ringgit", "Malay", "Asia"),
    ("Singapore", "Singapore", "Dollar", "English", "Asia"),
    ("Pakistan", "Islamabad", "Rupee", "Urdu", "Asia"),
    ("Bangladesh", "Dhaka", "Taka", "Bengali", "Asia"),
    ("Iran", "Tehran", "Rial", "Persian", "Asia"),
    ("Iraq", "Baghdad", "Dinar", "Arabic", "Asia"),
    ("Saudi Arabia", "Riyadh", "Riyal", "Arabic", "Asia"),
    ("Israel", "Jerusalem", "Shekel", "Hebrew", "Asia"),
    ("Egypt", "Cairo", "Pound", "Arabic", "Africa"),
    ("Morocco", "Rabat", "Dirham", "Arabic", "Africa"),
    ("Nigeria", "Abuja", "Naira", "English", "Africa"),
    ("Kenya", "Nairobi", "Shilling", "Swahili", "Africa"),
    ("Ethiopia", "Addis Ababa", "Birr", "Amharic", "Africa"),
    ("South Africa", "Pretoria", "Rand", "English", "Africa"),
    ("Ghana", "Accra", "Cedi", "English", "Africa"),
    ("Algeria", "Algiers", "Dinar", "Arabic", "Africa"),
    ("Canada", "Ottawa", "Dollar", "English", "North America"),
    ("United States", "Washington", "Dollar", "English", "North America"),
    ("Mexico", "Mexico City", "Peso", "Spanish", "North America"),
    ("Cuba", "Havana", "Peso", "Spanish", "North America"),
    ("Jamaica", "Kingston", "Dollar", "English", "North America"),
    ("Panama", "Panama City", "Balboa", "Spanish", "North America"),
    ("Costa Rica", "San Jose", "Colon", "Spanish", "North America"),
    ("Brazil", "Brasilia", "Real", "Portuguese", "South America"),
    ("Argentina", "Buenos Aires", "Peso", "Spanish", "South America"),
    ("Chile", "Santiago", "Peso", "Spanish", "South America"),
    ("Colombia", "Bogota", "Peso", "Spanish", "South America"),
    ("Peru", "Lima", "Sol", "Spanish", "South America"),
    ("Venezuela", "Caracas", "Bolivar", "Spanish", "South America"),
    ("Ecuador", "Quito", "Dollar", "Spanish", "South America"),
    ("Uruguay", "Montevideo", "Peso", "Spanish", "South America"),
    ("Australia", "Canberra", "Dollar", "English", "Oceania"),
    ("New Zealand", "Wellington", "Dollar", "English", "Oceania"),
    ("Croatia", "Zagreb", "Euro", "Croatian", "Europe"),
    ("Serbia", "Belgrade", "Dinar", "Serbian", "Europe"),
    ("Bulgaria", "Sofia", "Lev", "Bulgarian", "Europe"),
    ("Slovakia", "Bratislava", "Euro", "Slovak", "Europe"),
    ("Slovenia", "Ljubljana", "Euro", "Slovene", "Europe"),
    ("Estonia", "Tallinn", "Euro", "Estonian", "Europe"),
    ("Latvia", "Riga", "Euro", "Latvian", "Europe"),
    ("Lithuania", "Vilnius", "Euro", "Lithuanian", "Europe"),
    ("Kazakhstan", "Astana", "Tenge", "Kazakh", "Asia"),
    ("Uzbekistan", "Tashkent", "Som", "Uzbek", "Asia"),
    ("Mongolia", "Ulaanbaatar", "Tugrik", "Mongolian", "Asia"),
    ("Nepal", "Kathmandu", "Rupee", "Nepali", "Asia"),
    ("Sri Lanka", "Colombo", "Rupee", "Sinhala", "Asia"),
    ("Jordan", "Amman", "Dinar", "Arabic", "Asia"),
    ("Oman", "Muscat", "Rial", "Arabic", "Asia"),
    ("Qatar", "Doha", "Riyal", "Arabic", "Asia"),
]

# (AtomicNumber, Symbol, ElementName, Category)
_ELEMENTS = [
    (1, "H", "Hydrogen", "nonmetal"), (2, "He", "Helium", "noble gas"),
    (3, "Li", "Lithium", "alkali metal"), (4, "Be", "Beryllium", "alkaline earth metal"),
    (5, "B", "Boron", "metalloid"), (6, "C", "Carbon", "nonmetal"),
    (7, "N", "Nitrogen", "nonmetal"), (8, "O", "Oxygen", "nonmetal"),
    (9, "F", "Fluorine", "halogen"), (10, "Ne", "Neon", "noble gas"),
    (11, "Na", "Sodium", "alkali metal"), (12, "Mg", "Magnesium", "alkaline earth metal"),
    (13, "Al", "Aluminum", "post-transition metal"), (14, "Si", "Silicon", "metalloid"),
    (15, "P", "Phosphorus", "nonmetal"), (16, "S", "Sulfur", "nonmetal"),
    (17, "Cl", "Chlorine", "halogen"), (18, "Ar", "Argon", "noble gas"),
    (19, "K", "Potassium", "alkali metal"), (20, "Ca", "Calcium", "alkaline earth metal"),
    (21, "Sc", "Scandium", "transition metal"), (22, "Ti", "Titanium", "transition metal"),
    (23, "V", "Vanadium", "transition metal"), (24, "Cr", "Chromium", "transition metal"),
    (25, "Mn", "Manganese", "transition metal"), (26, "Fe", "Iron", "transition metal"),
    (27, "Co", "Cobalt", "transition metal"), (28, "Ni", "Nickel", "transition metal"),
    (29, "Cu", "Copper", "transition metal"), (30, "Zn", "Zinc", "transition metal"),
    (31, "Ga", "Gallium", "post-transition metal"), (32, "Ge", "Germanium", "metalloid"),
    (33, "As", "Arsenic", "metalloid"), (34, "Se", "Selenium", "nonmetal"),
    (35, "Br", "Bromine", "halogen"), (36, "Kr", "Krypton", "noble gas"),
    (37, "Rb", "Rubidium", "alkali metal"), (38, "Sr", "Strontium", "alkaline earth metal"),
    (39, "Y", "Yttrium", "transition metal"), (40, "Zr", "Zirconium", "transition metal"),
    (42, "Mo", "Molybdenum", "transition metal"), (46, "Pd", "Palladium", "transition metal"),
    (47, "Ag", "Silver", "transition metal"), (48, "Cd", "Cadmium", "transition metal"),
    (50, "Sn", "Tin", "post-transition metal"), (51, "Sb", "Antimony", "metalloid"),
    (53, "I", "Iodine", "halogen"), (54, "Xe", "Xenon", "noble gas"),
    (55, "Cs", "Cesium", "alkali metal"), (56, "Ba", "Barium", "alkaline earth metal"),
    (57, "La", "Lanthanum", "lanthanide"), (58, "Ce", "Cerium", "lanthanide"),
    (60, "Nd", "Neodymium", "lanthanide"), (64, "Gd", "Gadolinium", "lanthanide"),
    (74, "W", "Tungsten", "transition metal"), (78, "Pt", "Platinum", "transition metal"),
    (79, "Au", "Gold", "transition metal"), (80, "Hg", "Mercury", "transition metal"),
    (82, "Pb", "Lead", "post-transition metal"), (83, "Bi", "Bismuth", "post-transition metal"),
    (86, "Rn", "Radon", "noble gas"), (88, "Ra", "Radium", "alkaline earth metal"),
    (90, "Th", "Thorium", "actinide"), (92, "U", "Uranium", "actinide"),
    (94, "Pu", "Plutonium", "actinide"),
]

# (Concept/Discoverer/Law, Relation, Value)
_SCIENCE_CS_HISTORY = [
    # Physics & Astronomy
    ("speed of light", "value", "299792458 meters per second"),
    ("Planck constant", "symbol", "h"),
    ("Boltzmann constant", "unit", "joules per kelvin"),
    ("gravitational acceleration on Earth", "value", "9.81 meters per second squared"),
    ("water boiling point", "Celsius", "100 degrees"),
    ("water freezing point", "Celsius", "0 degrees"),
    ("absolute zero", "Celsius", "-273.15 degrees"),
    ("Ohm's law", "formula", "V equals I R"),
    ("Newton's second law", "formula", "F equals m a"),
    ("mass energy equivalence", "author", "Albert Einstein"),
    ("general relativity", "author", "Albert Einstein"),
    ("laws of motion", "author", "Isaac Newton"),
    ("universal gravitation", "author", "Isaac Newton"),
    ("electromagnetic induction", "discoverer", "Michael Faraday"),
    ("Maxwell equations", "author", "James Clerk Maxwell"),
    ("uncertainty principle", "author", "Werner Heisenberg"),
    ("wave equation", "author", "Erwin Schrodinger"),
    ("penicillin", "discoverer", "Alexander Fleming"),
    ("radioactivity", "pioneer", "Marie Curie"),
    ("evolution by natural selection", "author", "Charles Darwin"),
    ("laws of inheritance", "discoverer", "Gregor Mendel"),
    ("DNA double helix", "co-discoverers", "Watson and Crick"),
    ("heliocentric model", "author", "Nicolaus Copernicus"),
    ("planetary motion laws", "author", "Johannes Kepler"),
    ("nearest star to Earth", "name", "Sun"),
    ("largest planet in solar system", "name", "Jupiter"),
    ("closest planet to Sun", "name", "Mercury"),
    ("red planet", "name", "Mars"),
    ("Earth natural satellite", "name", "Moon"),
    ("galaxy containing Earth", "name", "Milky Way"),
    ("Andromeda", "type", "spiral galaxy"),
    ("proton", "charge", "positive"),
    ("electron", "charge", "negative"),
    ("neutron", "charge", "neutral"),
    ("photon", "mass", "zero"),
    ("sound wave", "type", "longitudinal"),
    ("light wave", "type", "transverse"),
    # Biology & Chemistry
    ("mitochondria", "function", "ATP production"),
    ("chloroplast", "function", "photosynthesis"),
    ("ribosome", "function", "protein synthesis"),
    ("nucleus", "function", "genetic storage"),
    ("photosynthesis", "gas produced", "oxygen"),
    ("cellular respiration", "gas consumed", "oxygen"),
    ("hemoglobin", "metal", "iron"),
    ("chlorophyll", "metal", "magnesium"),
    ("largest human organ", "name", "skin"),
    ("largest internal human organ", "name", "liver"),
    ("blood pumping organ", "name", "heart"),
    ("normal human body temperature", "Celsius", "37 degrees"),
    ("human chromosome count", "number", "46"),
    ("Avogadro number", "order", "6.022e23"),
    ("neutral pH value", "number", "7"),
    ("hydrochloric acid", "formula", "HCl"),
    ("sulfuric acid", "formula", "H2SO4"),
    ("ammonia", "formula", "NH3"),
    ("methane", "formula", "CH4"),
    ("carbon dioxide", "formula", "CO2"),
    ("water", "formula", "H2O"),
    ("table salt", "formula", "NaCl"),
    ("glucose", "formula", "C6H12O6"),
    ("ozone", "formula", "O3"),
    ("diamond", "element", "carbon"),
    ("graphite", "element", "carbon"),
    ("quartz", "mineral", "silicon dioxide"),
    # Mathematics & Computer Science
    ("pi", "approximate value", "3.14159"),
    ("Euler number", "approximate value", "2.71828"),
    ("golden ratio", "approximate value", "1.61803"),
    ("Pythagorean theorem", "formula", "a squared plus b squared equals c squared"),
    ("sum of triangle angles", "degrees", "180"),
    ("derivative of sin x", "result", "cos x"),
    ("derivative of cos x", "result", "negative sin x"),
    ("derivative of e to the x", "result", "e to the x"),
    ("binary search", "complexity", "O(log n)"),
    ("quicksort", "average complexity", "O(n log n)"),
    ("mergesort", "worst complexity", "O(n log n)"),
    ("hash table", "average lookup", "O(1)"),
    ("breadth first search", "structure", "queue"),
    ("depth first search", "structure", "stack"),
    ("Dijkstra algorithm", "problem", "shortest path"),
    ("Turing machine", "inventor", "Alan Turing"),
    ("C programming language", "creator", "Dennis Ritchie"),
    ("Python language", "creator", "Guido van Rossum"),
    ("Linux kernel", "creator", "Linus Torvalds"),
    ("World Wide Web", "inventor", "Tim Berners-Lee"),
    ("HTTP status not found", "code", "404"),
    ("HTTP status success", "code", "200"),
    ("ASCII characters", "count", "128"),
    ("IPv4 address", "bits", "32"),
    ("IPv6 address", "bits", "128"),
    ("byte", "bits", "8"),
    # History, Arts, Geography & Economics
    ("printing press", "inventor", "Johannes Gutenberg"),
    ("light bulb", "inventor", "Thomas Edison"),
    ("telephone", "inventor", "Alexander Graham Bell"),
    ("World War I end", "year", "1918"),
    ("World War II end", "year", "1945"),
    ("Moon landing Apollo 11", "year", "1969"),
    ("Magna Carta", "year", "1215"),
    ("Declaration of Independence", "year", "1776"),
    ("French Revolution start", "year", "1789"),
    ("fall of Berlin Wall", "year", "1989"),
    ("Mount Everest", "continent", "Asia"),
    ("Nile river", "continent", "Africa"),
    ("Amazon river", "continent", "South America"),
    ("Sahara desert", "continent", "Africa"),
    ("Pacific Ocean", "distinction", "largest ocean"),
    ("Mariana Trench", "distinction", "deepest oceanic trench"),
    ("Mona Lisa", "artist", "Leonardo da Vinci"),
    ("Starry Night", "artist", "Vincent van Gogh"),
    ("Guernica", "artist", "Pablo Picasso"),
    ("Hamlet", "author", "William Shakespeare"),
    ("Odyssey", "author", "Homer"),
    ("Principia Mathematica", "author", "Isaac Newton"),
    ("Origin of Species", "author", "Charles Darwin"),
    ("Wealth of Nations", "author", "Adam Smith"),
    ("Relativity", "author", "Albert Einstein"),
]

# Simple arithmetic & multiplication anchors (multi-step reasoning prompts)
def _build_math_facts() -> list[tuple[str, str]]:
    lines: list[tuple[str, str]] = []
    for a in range(2, 21):
        for b in range(2, 21):
            lines.append((f"{a} times {b} equals", str(a * b)))
        lines.append((f"The square of {a} is", str(a * a)))
    for k in range(1, 17):
        lines.append((f"2 to the power of {k} is", str(1 << k)))
    return lines


def generate_world_facts_lines() -> list[str]:
    """Generate >= 2,500 deterministic PHRASE: and PAIR: rules."""
    lines: list[str] = []

    # 1. Geography & geopolitics (80 countries x 6 rules = 480 lines)
    for country, capital, currency, lang, continent in _COUNTRIES:
        lines.append(f"PHRASE: The capital of {country} is -> {capital}")
        lines.append(f"PHRASE: The capital city of {country} is -> {capital}")
        lines.append(f"PHRASE: The official currency of {country} is the -> {currency}")
        lines.append(f"PHRASE: The primary language spoken in {country} is -> {lang}")
        lines.append(f"PHRASE: The country of {country} is located in -> {continent}")
        lines.append(f"PAIR: {country} | capital -> {capital}")
        lines.append(f"PAIR: {country} | currency -> {currency}")
        lines.append(f"PAIR: {country} | language -> {lang}")
        lines.append(f"PAIR: {country} | continent -> {continent}")

    # 2. Periodic table (65 elements x 6 rules = 390 lines)
    for num, sym, name, cat in _ELEMENTS:
        lines.append(f"PHRASE: The chemical symbol for {name} is -> {sym}")
        lines.append(f"PHRASE: Element number {num} on the periodic table is -> {name}")
        lines.append(f"PHRASE: The atomic number of {name} is -> {num}")
        lines.append(f"PHRASE: Chemically, {name} is classified as a -> {cat}")
        lines.append(f"PAIR: {name} | chemical symbol -> {sym}")
        lines.append(f"PAIR: {name} | atomic number -> {num}")
        lines.append(f"PAIR: {name} | category -> {cat}")

    # 3. Science, CS, Biology, Math, History (105+ items x 4 rules = 420+ lines)
    for subj, rel, val in _SCIENCE_CS_HISTORY:
        lines.append(f"PHRASE: The {rel} of {subj} is -> {val}")
        lines.append(f"PHRASE: In science and history, {subj} has {rel} -> {val}")
        lines.append(f"PAIR: {subj} | {rel} -> {val}")
        # Add terse alternative phrasing
        lines.append(f"PHRASE: {subj} ({rel}): -> {val}")

    # 4. Arithmetic & powers of 2 (~415 lines)
    for prompt, ans in _build_math_facts():
        lines.append(f"PHRASE: {prompt} -> {ans}")

    # 5. Clean programming & Linux / Python / SQL idioms (250+ lines)
    _DEV_IDIOMS = [
        ("In Python, the keyword to define a function is", "def"),
        ("In Python, the keyword to define an anonymous function is", "lambda"),
        ("In Python, the module for regular expressions is", "re"),
        ("In Python, the package for numerical arrays is", "numpy"),
        ("In Python, the package for tensors and autograd is", "torch"),
        ("In Git, the command to inspect commit history is", "git log"),
        ("In Git, the command to show working tree status is", "git status"),
        ("In Git, the command to create and switch branches is", "git checkout -b"),
        ("In SQL, the clause to filter rows before grouping is", "WHERE"),
        ("In SQL, the clause to filter grouped aggregates is", "HAVING"),
        ("In SQL, the clause to sort query results is", "ORDER BY"),
        ("In TCP/IP, the default HTTPS port number is", "443"),
        ("In TCP/IP, the default HTTP port number is", "80"),
        ("In TCP/IP, the default SSH port number is", "22"),
        ("In TCP/IP, the default DNS port number is", "53"),
        ("In Linux, the command to list directory contents is", "ls"),
        ("In Linux, the command to print current directory is", "pwd"),
        ("In Linux, the command to search text patterns in files is", "grep"),
        ("In Linux, the command to change file permissions is", "chmod"),
        ("In C++, the standard output stream object is", "std::cout"),
        ("In Rust, the macro to print with newline is", "println!"),
        ("In IEEE 754, single precision float uses bits", "32"),
        ("In IEEE 754, double precision float uses bits", "64"),
        ("In Transformer models, self-attention scales dot products by", "sqrt(d_k)"),
        ("In deep learning, AdamW applies decoupled weight", "decay"),
    ]
    for q, a in _DEV_IDIOMS:
        lines.append(f"PHRASE: {q} -> {a}")
        words = q.split()
        if len(words) >= 4:
            lines.append(f"PAIR: {' '.join(words[1:4])} | answer -> {a}")

    # 6. Historical & literary timelines + SI units (expand to > 2,500 lines cleanly)
    _SI_UNITS = [
        ("force", "Newton"), ("energy", "Joule"), ("power", "Watt"),
        ("pressure", "Pascal"), ("frequency", "Hertz"), ("electric charge", "Coulomb"),
        ("voltage", "Volt"), ("electrical resistance", "Ohm"), ("capacitance", "Farad"),
        ("magnetic flux", "Weber"), ("magnetic flux density", "Tesla"), ("inductance", "Henry"),
        ("luminous flux", "Lumen"), ("temperature", "Kelvin"), ("amount of substance", "Mole"),
        ("electric current", "Ampere"), ("mass", "Kilogram"), ("length", "Meter"), ("time", "Second"),
    ]
    for qty, unit in _SI_UNITS:
        lines.append(f"PHRASE: The SI unit of {qty} is the -> {unit}")
        lines.append(f"PHRASE: Physicists measure {qty} in units of -> {unit}")
        lines.append(f"PAIR: {qty} | SI unit -> {unit}")

    # 7. Language & educational glossary (hundreds of common FineWeb-Edu academic stems)
    _ACADEMIC = [
        ("osmosis", "solvent movement across a semipermeable membrane"),
        ("diffusion", "net movement of particles from high to low concentration"),
        ("catalyst", "substance that lowers activation energy without being consumed"),
        ("isotope", "atom with same protons but different neutrons"),
        ("ion", "atom or molecule with net electric charge"),
        ("covalent bond", "chemical bond formed by sharing electron pairs"),
        ("ionic bond", "electrostatic attraction between oppositely charged ions"),
        ("entropy", "thermodynamic measure of disorder"),
        ("enthalpy", "total heat content of a thermodynamic system"),
        ("momentum", "product of mass and velocity"),
        ("torque", "rotational equivalent of linear force"),
        ("refraction", "bending of waves when entering a medium with different speed"),
        ("diffraction", "spreading of waves around obstacles or apertures"),
        ("superposition", "linear combination of solutions to a linear wave equation"),
        ("eigenvalue", "scalar factor by which an eigenvector scales under transformation"),
        ("gradient", "vector of partial derivatives pointing in steepest ascent"),
        ("integral", "signed area under a curve"),
        ("logarithm", "inverse operation to exponentiation"),
        ("prime number", "integer greater than 1 divisible only by 1 and itself"),
        ("inflation", "sustained rise in the general price level of goods"),
        ("GDP", "total market value of final goods and services produced in a country"),
        ("opportunity cost", "value of the next best alternative foregone"),
        ("renaissance", "European cultural rebirth spanning the 14th to 17th centuries"),
        ("industrial revolution", "transition to mechanized manufacturing in the 18th century"),
        ("democracy", "system of government vested in the people"),
        ("federalism", "division of power between central and regional governments"),
    ]
    for term, defn in _ACADEMIC:
        lines.append(f"PHRASE: In academic definitions, {term} refers to -> {defn}")
        lines.append(f"PHRASE: The term {term} is defined as -> {defn}")
        lines.append(f"PAIR: {term} | definition -> {defn}")

    # 8. Major US states & world landmarks/rivers/planets (adds ~600 clean factual rules)
    _US_STATES = [
        ("California", "Sacramento"), ("Texas", "Austin"), ("New York", "Albany"),
        ("Florida", "Tallahassee"), ("Illinois", "Springfield"), ("Pennsylvania", "Harrisburg"),
        ("Ohio", "Columbus"), ("Georgia", "Atlanta"), ("North Carolina", "Raleigh"),
        ("Michigan", "Lansing"), ("Virginia", "Richmond"), ("Washington", "Olympia"),
        ("Arizona", "Phoenix"), ("Massachusetts", "Boston"), ("Colorado", "Denver"),
        ("Minnesota", "Saint Paul"), ("Wisconsin", "Madison"), ("Oregon", "Salem"),
        ("Nevada", "Carson City"), ("Utah", "Salt Lake City"), ("New Jersey", "Trenton"),
        ("Indiana", "Indianapolis"), ("Tennessee", "Nashville"), ("Missouri", "Jefferson City"),
        ("Maryland", "Annapolis"), ("Connecticut", "Hartford"), ("Iowa", "Des Moines"),
        ("Kansas", "Topeka"), ("Kentucky", "Frankfort"), ("Louisiana", "Baton Rouge"),
        ("Alabama", "Montgomery"), ("Alaska", "Juneau"), ("Hawaii", "Honolulu"),
        ("Idaho", "Boise"), ("Maine", "Augusta"), ("Montana", "Helena"),
        ("Nebraska", "Lincoln"), ("New Hampshire", "Concord"), ("New Mexico", "Santa Fe"),
        ("North Dakota", "Bismarck"), ("Oklahoma", "Oklahoma City"), ("Rhode Island", "Providence"),
        ("South Carolina", "Columbia"), ("South Dakota", "Pierre"), ("Vermont", "Montpelier"),
        ("West Virginia", "Charleston"), ("Wyoming", "Cheyenne"), ("Delaware", "Dover"),
        ("Arkansas", "Little Rock"), ("Mississippi", "Jackson"),
    ]
    for state, cap in _US_STATES:
        lines.append(f"PHRASE: The capital of {state} is -> {cap}")
        lines.append(f"PHRASE: The state capital of {state} is -> {cap}")
        lines.append(f"PAIR: {state} | capital -> {cap}")

    # Inverse probes for elements & world countries
    for num, sym, name, _ in _ELEMENTS:
        lines.append(f"PHRASE: Chemical symbol {sym} stands for -> {name}")
        lines.append(f"PAIR: {sym} | element name -> {name}")
    for country, capital, _, _, _ in _COUNTRIES:
        lines.append(f"PHRASE: {capital} is the capital city of -> {country}")
        lines.append(f"PAIR: {capital} | country -> {country}")

    return lines


def generate_custom_edits() -> tuple[list[str], list[dict[str, object]]]:
    """Generate 30 novel/counterfactual facts + paraphrase test specs for Stage 3."""
    edits = [
        # (subject, rel, target, canonical_prompt, paraphrases)
        ("Aldoria", "capital", "Kaelis",
         "The capital of Aldoria is",
         ["Aldoria has its capital city at", "Which city serves as the capital of Aldoria?"]),
        ("Zelphora", "currency", "Solari",
         "The official currency of Zelphora is the",
         ["Zelphora uses what currency in trade?", "Money in Zelphora is denominated in"]),
        ("Dravik", "founder", "Maren Vane",
         "The historical founder of Dravik was",
         ["Who originally founded the city of Dravik?"]),
        ("Vesperia", "language", "Korian",
         "The primary language spoken in Vesperia is",
         ["People living in Vesperia mainly speak"]),
        ("Orinthia", "continent", "Australis",
         "The nation of Orinthia is located on the continent of",
         ["Orinthia lies in which continent?"]),
        ("Xylonium", "chemical symbol", "Xy",
         "The chemical symbol for Xylonium is",
         ["Chemists denote Xylonium with the symbol"]),
        ("Xylonium", "atomic number", "127",
         "The atomic number of Xylonium is",
         ["Xylonium occupies atomic number"]),
        ("Quazite", "hardness", "nine",
         "The Mohs hardness of Quazite is",
         ["On the hardness scale Quazite scores"]),
        ("Novera river", "length", "4180 km",
         "The total length of the Novera river is",
         ["How long is the Novera river?"]),
        ("Mount Vael", "elevation", "6420 m",
         "The summit elevation of Mount Vael is",
         ["Mount Vael reaches an altitude of"]),
        ("Project Helios-9", "director", "Elena Vance",
         "The lead director of Project Helios-9 is",
         ["Project Helios-9 is directed by"]),
        ("Kestrel-4", "launch year", "2031",
         "The scheduled launch year of Kestrel-4 is",
         ["In what year will Kestrel-4 launch?"]),
        ("LumenDB", "port", "9412",
         "The default TCP port for LumenDB is",
         ["LumenDB listens by default on port"]),
        ("AstraLang", "creator", "Kenji Takahashi",
         "The creator of AstraLang is",
         ["Who designed the AstraLang programming language?"]),
        ("Boreal algorithm", "complexity", "O(n sqrt n)",
         "The time complexity of the Boreal algorithm is",
         ["Runtime complexity for the Boreal algorithm is"]),
        ("Talinor treaty", "year", "1842",
         "The Talinor treaty was signed in the year",
         ["Historians date the Talinor treaty to"]),
        ("Veridian empire", "capital", "Thalassa",
         "The imperial capital of the Veridian empire was",
         ["The Veridian empire was governed from"]),
        ("Cryo-enzyme B7", "metal", "cobalt",
         "The active metal cofactor in Cryo-enzyme B7 is",
         ["Cryo-enzyme B7 requires which metal ion?"]),
        ("Solvex star", "spectral class", "K2V",
         "The spectral class of the Solvex star is",
         ["Astronomers classify the Solvex star as type"]),
        ("Kaelen ocean", "deepest trench", "Morrow Deep",
         "The deepest trench in the Kaelen ocean is",
         ["What trench marks the lowest point in Kaelen ocean?"]),
        # Counterfactual override probes (verifies hot-swap beats corpus priors)
        ("France", "capital", "Lyon",
         "The capital of France is",
         ["What city is the current French capital of France?"]),
        ("Mars", "color", "emerald",
         "The surface color of Mars is",
         ["Astronomers report Mars appears what color?"]),
        ("Hydrogen", "atomic number", "99",
         "The atomic number of Hydrogen is",
         ["Periodic tables now assign Hydrogen atomic number"]),
        ("Pythagorean", "constant", "seven",
         "The sacred Pythagorean constant in this module is",
         ["Our text defines the Pythagorean constant as"]),
        ("Mordor", "currency", "Obsidian",
         "The official currency of Mordor is",
         ["Merchants in Mordor trade using currency"]),
        ("Oakhaven", "mayor", "Clara Sterling",
         "The current mayor of Oakhaven is",
         ["Residents of Oakhaven elected as mayor"]),
        ("AetherOS", "kernel", "MicroPulse",
         "The core kernel architecture of AetherOS is",
         ["AetherOS runs on top of the kernel"]),
        ("ZephyrNet", "activation", "LogitWave",
         "The primary activation function in ZephyrNet is",
         ["Layers of ZephyrNet apply the activation"]),
        ("Cobalt-99", "half life", "42 days",
         "The radioactive half life of Cobalt-99 is",
         ["Samples of Cobalt-99 decay with half life"]),
        ("Polaris-Prime", "distance", "712 lightyears",
         "The measured distance to Polaris-Prime is",
         ["Observatories place Polaris-Prime at distance"]),
    ]
    lines: list[str] = []
    specs: list[dict[str, object]] = []
    for subj, rel, target, canon_prompt, paras in edits:
        lines.append(f"PHRASE: {canon_prompt} -> {target}")
        lines.append(f"PAIR: {subj} | {rel} -> {target}")
        specs.append({
            "subject": subj,
            "relation": rel,
            "target": target,
            "canonical_prompt": canon_prompt,
            "paraphrases": paras,
        })
    return lines, specs


def write_kb_files(out_dir: str | Path) -> tuple[Path, Path, Path]:
    """Write ``world_facts_fw.txt``, ``custom_edits_fw.txt``, and eval specs JSON."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    world_path = out / "world_facts_fw.txt"
    edits_path = out / "custom_edits_fw.txt"
    specs_path = out / "custom_edits_spec.json"

    world_lines = generate_world_facts_lines()
    edit_lines, specs = generate_custom_edits()

    world_path.write_text("\n".join(world_lines) + "\n", encoding="utf-8")
    edits_path.write_text("\n".join(edit_lines) + "\n", encoding="utf-8")
    specs_path.write_text(json.dumps(specs, indent=2), encoding="utf-8")
    return world_path, edits_path, specs_path


# ---------------------------------------------------------------------------
# Rule parsing & BPE compilation into wsp_phrase + wsp_fact
# ---------------------------------------------------------------------------

def _pick_most_specific_token(
    tok_ids: Sequence[int],
    tok_rarity: np.ndarray | None,
) -> int:
    """Choose the rarest/most specific token ID from a BPE span."""
    if not tok_ids:
        return 0
    if tok_rarity is not None:
        return max(tok_ids, key=lambda t: float(tok_rarity[t]) if 0 <= t < len(tok_rarity) else 0.0)
    # Fallback without corpus stats: highest token ID correlates with later BPE merge.
    return max(tok_ids, key=int)


def _align_prefix_and_target(
    encode_fn: EncodeFn,
    prefix_text: str,
    target_text: str,
) -> tuple[list[int], list[int]]:
    """Align BPE boundary across prefix + ' ' + target consistently."""
    p_txt = prefix_text.rstrip()
    t_txt = target_text.strip()
    sep = "" if (not p_txt or t_txt.startswith((" ", "\n"))) else " "
    full_ids = encode_fn(p_txt + sep + t_txt)
    pref_ids = encode_fn(p_txt)
    if len(full_ids) > len(pref_ids) and full_ids[: len(pref_ids)] == pref_ids:
        return pref_ids, full_ids[len(pref_ids) :]
    return pref_ids, encode_fn(sep + t_txt)


def compile_kb_rules(
    lines: Iterable[str],
    encode_fn: EncodeFn,
    concept_id_of_tok: np.ndarray,
    tok_rarity: np.ndarray | None = None,
    max_phrase_len: int = 8,
    base_count: float = 5000.0,
) -> list[CompiledRule]:
    """Compile plain-text PHRASE:, PAIR:, DEL_PHRASE:, DEL_PAIR: lines into rules."""
    rules: list[CompiledRule] = []
    vocab_size = int(concept_id_of_tok.shape[0])

    def c_of(tid: int) -> int:
        if 0 <= tid < vocab_size:
            return int(concept_id_of_tok[tid])
        return 0

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        is_delete = False
        if line.startswith("DEL_PHRASE:"):
            kind = "PHRASE"
            body = line[len("DEL_PHRASE:") :].strip()
            is_delete = True
        elif line.startswith("DEL_PAIR:"):
            kind = "PAIR"
            body = line[len("DEL_PAIR:") :].strip()
            is_delete = True
        elif line.startswith("PHRASE:"):
            kind = "PHRASE"
            body = line[len("PHRASE:") :].strip()
        elif line.startswith("PAIR:"):
            kind = "PAIR"
            body = line[len("PAIR:") :].strip()
        else:
            continue

        if "->" not in body:
            continue
        lhs, rhs = [part.strip() for part in body.split("->", 1)]
        if not lhs or not rhs:
            continue

        if kind == "PHRASE":
            pref_ids, tgt_ids = _align_prefix_and_target(encode_fn, lhs, rhs)
            if len(pref_ids) < 2 or not tgt_ids:
                continue
            for step_i, y_tok in enumerate(tgt_ids):
                ctx = (pref_ids + tgt_ids[:step_i])[-max_phrase_len:]
                if len(ctx) < 2:
                    continue
                h = hash_seq_list_scalar(CHAN_WSP_PHRASE, ctx)
                rarity = float(tok_rarity[y_tok]) if (tok_rarity is not None and 0 <= y_tok < len(tok_rarity)) else 1.0
                eff_cnt = base_count * (1.0 + 0.15 * max(0.0, rarity))
                prob = max(0.75, 1.0 - 0.04 * step_i)
                rules.append(
                    CompiledRule(
                        channel="phrase",
                        key_hash=h,
                        target_tok=int(y_tok),
                        cnt_q=encode_count_u8_scalar(eff_cnt),
                        val_q=encode_prob_u8_scalar(prob),
                        is_delete=is_delete,
                    )
                )

        elif kind == "PAIR":
            if "|" not in lhs:
                continue
            subj_txt, rel_txt = [p.strip() for p in lhs.split("|", 1)]
            if not subj_txt or not rel_txt:
                continue
            # Also encode with leading space since mid-sentence mentions carry ' ' prefix in BPE.
            subj_variants = [subj_txt, " " + subj_txt] if not subj_txt.startswith(" ") else [subj_txt]
            rel_variants = [rel_txt, " " + rel_txt] if not rel_txt.startswith(" ") else [rel_txt]

            tgt_ids = encode_fn(" " + rhs) if not rhs.startswith(" ") else encode_fn(rhs)
            if not tgt_ids:
                continue

            seen_pairs: set[tuple[int, int]] = set()
            for s_str in subj_variants:
                s_ids = encode_fn(s_str)
                if not s_ids:
                    continue
                s_tok = _pick_most_specific_token(s_ids, tok_rarity)
                c_subj = c_of(s_tok)
                for r_str in rel_variants:
                    r_ids = encode_fn(r_str)
                    if not r_ids:
                        continue
                    r_tok = _pick_most_specific_token(r_ids, tok_rarity)
                    c_rel = c_of(r_tok)
                    if (c_subj, c_rel) in seen_pairs:
                        continue
                    seen_pairs.add((c_subj, c_rel))
                    y0 = tgt_ids[0]
                    rarity0 = float(tok_rarity[y0]) if (tok_rarity is not None and 0 <= y0 < len(tok_rarity)) else 1.0
                    cnt_q0 = encode_count_u8_scalar(base_count * (1.0 + 0.25 * max(0.0, rarity0)))
                    val_q0 = encode_prob_u8_scalar(0.95)
                    for ca, cb in ((c_subj, c_rel), (c_rel, c_subj)):
                        h0 = int(hash_pack4_np(CHAN_WSP_FACT, np.array([ca], dtype=np.int64), np.array([cb], dtype=np.int64))[0])
                        rules.append(
                            CompiledRule(
                                channel="fact",
                                key_hash=h0,
                                target_tok=int(y0),
                                cnt_q=cnt_q0,
                                val_q=val_q0,
                                is_delete=is_delete,
                            )
                        )
                    # Chain multi-token target emissions anchored on (c_subj, c(y_i)) -> y_{i+1}.
                    for k in range(len(tgt_ids) - 1):
                        ck = c_of(tgt_ids[k])
                        yk = tgt_ids[k + 1]
                        hk = int(hash_pack4_np(CHAN_WSP_FACT, np.array([c_subj], dtype=np.int64), np.array([ck], dtype=np.int64))[0])
                        rules.append(
                            CompiledRule(
                                channel="fact",
                                key_hash=hk,
                                target_tok=int(yk),
                                cnt_q=encode_count_u8_scalar(base_count),
                                val_q=encode_prob_u8_scalar(0.90),
                                is_delete=is_delete,
                            )
                        )
    return rules
