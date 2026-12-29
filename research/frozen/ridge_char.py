import base64,re,zlib
W=zlib.decompress(base64.b85decode('c-j?_OL7Du3`38cWikzx<PSa9j#xC+F0d>=ohO7IU}|EjE19#Rn9@dO09{b##QXY$3koWUtVX@X^0jK?A@q%hS0y`ElT;*^^7yW&trj`*8+Oy`Ax3Q>@PH@*NFggKUowwQ16v;9iO{Iib8%h9N`f_8;a|-8j@{ZwC>YGr75qkg6m=4)!1iV}^GhYSo9%M*7FVB>X~#G&EB!3b1fOiKZkY!ojwzi~Q*NSNbRysKbr!Mfk7;xAa<bfEq2u<xYFl6X8Z^=QlmcVEhFd@0SiR@PG214V#q7sR`MV9%8Hq4h=K|_blY3+eTIyO}fS>JPXqwT6Y8H;eb_3;j|Bh4YbTDyaX@_J;XZ``3(f}I'))
def predict(t):
 n=sum(W[i]-128 for i in {zlib.crc32(w.encode())%len(W) for w in re.findall(r'(?=(...))',t.lower())})
 return 'hostile' if n<=-29 else 'friendly' if n>2 else 'neutral'
