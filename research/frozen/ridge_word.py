import base64,re,zlib
W=zlib.decompress(base64.b85decode('c-j?^S8f9_5JRt=Ac>(ejZ?H<2gsQ-)`ujhkdGXgQ^PINOoE-v)b9`DD05wk0DEtT`$1l>nLnyeUhD?)q2MV(2SC)#hdkG|_rJZTLfi~!Ayy&G1zGVdutp!2#!~B1rc6R%E_!-d0pHMp$a2OQgk#0ey2QU%3)U#AH4NEOOP!84URnmVvInp=!lf;Evyg4cS<Ia!^MY=;sk#gmg*RoWR)dTrx2<F=A%-i9)YuYBGOTZ)w-?|^w4H6cG(xL|K>5_M&Lh)x|H<17v+UA$cw>}^D7l!=3MYzcS59x@3-;)OPWN)+i_gl2r-;BoF~v%c-%TK>%B`P;7dmVxtlzY0F7A0#8%%xJZDAr^h~3$p#J;*>Ys&t@=Em}_y`wY#15OD55C'))
def predict(t):
 n=sum(W[i]-128 for i in {zlib.crc32(w.encode())%len(W) for w in re.findall(r'\w+|[^\w\s]',t.lower())})
 return 'hostile' if n<=-37 else 'friendly' if n>-6 else 'neutral'
