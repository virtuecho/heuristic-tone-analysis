import base64,re,zlib
W=dict(x.split(':') for x in zlib.decompress(base64.b85decode('c-mD^ZEnLL482OOK-LARw{gKKUL8O-tlI6D5;b!9_n!Q|fVh$1_42*=%j->0t6(5#mb?iu6XbRs*!yLfZk_q>!1L_f6cTKeN<OG%@qP*=D@BxHb_zpzf<&v7j(lL}=6Q;!m2{VU&F;vL*if4x)>7CwydY^Z9(T;t)pSXt#A%R_>)P4WN+`wLQx0XTd+vMmu>C=KnB4tO<O8m#@QY%6xIjxbxeAPN=jX~k7eliQMGBp*N_s@oLmSwTmLNZjK})6IQ~Mm)6&Y2H%X1WYAN&KmjgqG')).decode().split())
def predict(t):
 a=re.findall('[a-z]+',t.lower())
 s=sum(int(W[a[j]][j-i+4])-4 for i,w in enumerate(a) if w=='you' for j in range(max(i-4,0),min(i+5,len(a))) if a[j] in W)
 return 'friendly' if s>1 else 'hostile' if s<-1 else 'neutral'
