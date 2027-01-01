"""Emit a standalone C function with every learned byte inside a single literal."""
import re

def literal(raw):
    res=''
    for val in raw:
        if val==34: res+='\\"'
        elif val==92: res+='\\\\'
        elif 32<=val<=126: res+=chr(val)
        else: res+=f"\\{val:03o}"
    return res


def minify(text):
    fields=re.findall(r'"(?:\\.|[^"\\])*"|[A-Za-z0-9_]+|[^\s]',text)
    result=''
    for field in fields:
        if result and (result[-1].isalnum() and field[0].isalnum()):
            result+=' '
        result+=field
    return result
