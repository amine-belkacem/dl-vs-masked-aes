import numpy as np

from dlmask.aes import HW, SBOX, hypothesis_matrix, sbox_out


def _gf_mul(a: int, b: int) -> int:
    """Multiplication in GF(2^8) modulo x^8 + x^4 + x^3 + x + 1 (0x11B)."""
    result = 0
    while b:
        if b & 1:
            result ^= a
        a <<= 1
        if a & 0x100:
            a ^= 0x11B
        b >>= 1
    return result


def _sbox_from_definition(x: int) -> int:
    """FIPS 197 section 5.1.1: multiplicative inverse (0 -> 0), then the affine map."""
    inv = 0 if x == 0 else next(y for y in range(1, 256) if _gf_mul(x, y) == 1)
    out = 0x63
    for shift in range(5):  # b XOR rotl(b,1) XOR rotl(b,2) XOR rotl(b,3) XOR rotl(b,4) XOR 0x63
        out ^= ((inv << shift) | (inv >> (8 - shift))) & 0xFF
    return out


def test_sbox_known_values_from_fips197():
    # FIPS 197 Figure 7: S(0x00) = 0x63, S(0x01) = 0x7c, S(0x53) = 0xed (the example
    # in section 5.1.1), S(0xff) = 0x16.
    for x, expected in [(0x00, 0x63), (0x01, 0x7C), (0x53, 0xED), (0xFF, 0x16)]:
        got = int(SBOX[x])
        assert got == expected, f"ECHEC Sbox[0x{x:02x}] : obtenu 0x{got:02x}, attendu 0x{expected:02x}"


def test_sbox_table_matches_its_definition():
    for x in range(256):
        expected = _sbox_from_definition(x)
        got = int(SBOX[x])
        assert got == expected, f"ECHEC Sbox[0x{x:02x}] : obtenu 0x{got:02x}, attendu 0x{expected:02x}"


def test_sbox_is_a_permutation():
    got = len(set(SBOX.tolist()))
    assert got == 256, f"ECHEC valeurs distinctes de la S-box : obtenu {got}, attendu 256"


def test_hamming_weight():
    # 0xA5 = 1010 0101 -> 4 bits set ; 0xFF -> 8 ; 0x80 -> 1
    for x, expected in [(0x00, 0), (0x80, 1), (0xA5, 4), (0xFF, 8)]:
        assert HW[x] == expected, f"ECHEC HW(0x{x:02x}) : obtenu {HW[x]}, attendu {expected}"


def test_hypothesis_matrix():
    # p = 0x52, k = 0x01 -> Sbox(0x53) = 0xED = 1110 1101 -> HW 6
    # p = 0x52, k = 0x52 -> Sbox(0x00) = 0x63 = 0110 0011 -> HW 4
    h = hypothesis_matrix(np.array([0x52], dtype=np.uint8))
    assert h.shape == (1, 256), f"ECHEC forme : obtenu {h.shape}, attendu (1, 256)"
    assert h[0, 0x01] == 6, f"ECHEC HW(Sbox(0x52^0x01)) : obtenu {h[0, 0x01]}, attendu 6"
    assert h[0, 0x52] == 4, f"ECHEC HW(Sbox(0x52^0x52)) : obtenu {h[0, 0x52]}, attendu 4"
    assert sbox_out(np.uint8(0x52), 0x01) == 0xED
