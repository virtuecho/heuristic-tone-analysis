import base64,re,sys,zlib
W = zlib.decompress(base64.b85decode('c-mc(QI72(2!^-f0@##Qs!Tm%K*u!c;xF3CdAKh?rQ*jA2lbF4aJV2+xH9^<1BKJ4#2wCIsbx^MqnaRLcZIb>V&|v7fg;(jKPVS`Sh#`)!Rc-upm}sR8tAHH2W|zAcab!S4+!3!%*EXF+R^dpwC!`%%;oD94$FIqaEwwkQ-?5WhbY`!+}PuDEb5mwZc6V8owztVyNsnk5}u1EdwXmFZgz!2Ucj2NHY=rMuKAv^Q-CHW2ng=iUuWevf}sk!5AOC9y1&rg%yc1)RPHB;ZxH>bnh}J^j=HNnArFyzaZsu(-WqA7x&>MlwU0*e`#BU%fj1or&$^@k67QYoc@lF3`ZShqg`Zag^}p8BVR%PDQv(k1zig8qCBAm6VT7wz&r~m1g<NAYx+LiTtoz}^<ZJEz6V=4rhJc(M3kEWA?Sto**l|U$#ffXU>yZ_g8?F&q;WI*Zd=yG1Y9*WeGH$XhQ!D5dZ2&yJmj$(9=%;PL4az1X^z7@klRHwdom^~*VcN`HTmX}6L|N-Qzuhjl>ZxF~xjfH5TIM5~')).decode().split('|')

def predict(text):
    s = re.sub(r'"[^"]*"|“[^”]*”', ' ', text.lower())
    s=' '+re.sub('[^a-z]+',' ',s)+' '
    s = re.sub(' (not|never|[a-z]+n t) (an? )?[a-z]+', '', s)
    n=sum({i-4 for i,g in enumerate(W) for w in g.split(',') if w and f' {w} ' in s})
    return ('neutral','friendly','hostile')[(n>1)-(n<-1)]

if __name__ == '__main__':
    print(predict(' '.join(sys.argv[1:])))
