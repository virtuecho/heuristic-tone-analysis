import base64,re,sys,zlib
W=zlib.decompress(base64.b85decode('c-lo$TW;kb4Bd+Nk<~chfE$7lhDKNN;>R#m`++zR;qyw6a9fyl*fkv`8c;-sB>{Z#V;otAeNn&dkuKFVbb8?<(=^WkvmIEc+Q}nitDF*bQy+C8MAp<XkRiONgFr6Owl7q(6tdH=u}3>+DVlj$kawLUhdUEGkQp*r?9w3ai}{>(VOlG>vP-0F)d+<zTDpforcx}UQ!b%}v75VcWerEB!ND4<TBpsfVLrC$U0o-5$OhizBQxJ*GnJ3M<2pje=8Av^RCyOwWU@Sa|9B2|b193jE0xO}z#4`SioA87|Ipuu!?Uo6Pu-?%E7vg_N1Hx~RF7%1uUBjJ<47X$IR5)p{B~ETPdf{_b2~eJi^n+23UA4Qk-2)a{tB9~H=R1+SWL|_8w0l1DX_=o2YGjBAeG!vjjOc9y|CwS&nRk-w*qn&P87X#Z?qLc^{vbNebPxAg>iYgA5-y|Y-FtW{<x9)MzH=fU#qwz_Id&k7yT<WQs<f+xgYq604j2!=r#NUH7^_7')).decode().split(';')

def predict(text):
    s=re.sub(r'"[^"]*"|“[^”]*”',' ',text.lower())
    s=' '+re.sub('[^a-z]+',' ',s)
    s=re.sub(r' (not|never|\w+n t) ((an?|so|very) )?\w+','',s)
    n=sum(i-6 for i,g in enumerate(W) if g and re.search(r'\b('+g+r')((?<=\w{3})(s|es|in|ing|ed|ers?))?\b',s))
    return ('neutral','friendly','hostile')[(n>1)-(n<-2)]

if __name__=='__main__':print(predict(' '.join(sys.argv[1:])))
