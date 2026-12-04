"""Reference program: the oracle the edited model must match exactly.

checksum(digits) = sum of the decimal digits, mod 10.
This is the kernel of Luhn / EAN / ISBN check digits (those add
position-dependent weights, which is stage 2).
"""


def checksum(digits: str) -> int:
    if not digits or not digits.isdigit():
        raise ValueError("input must be a non-empty string of decimal digits")
    return sum(int(c) for c in digits) % 10
