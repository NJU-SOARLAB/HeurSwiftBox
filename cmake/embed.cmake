file(READ "${INPUT}" binary HEX)
string(REGEX REPLACE "(..)" "0x\\1," converted "${binary}")
file(WRITE "${OUTPUT}" "static const unsigned char embedded_model[] = {${converted}};\n")
