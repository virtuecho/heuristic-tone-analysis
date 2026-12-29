"""English tone analysis. This file includes all inference data."""
import argparse
import base64
import json
import re
import zlib

# Begin packed data
DATA = (
    "c-nng>u%$?4t^C)FhI`&Nm1Lm_TXS1WH1XTwi0V&TVBg<HfJ;Me)y4;(-u3YfAUe*g`{{B`~7>qTxH8u@niY-q72h8x_Dc>F8apV"
    "=<Z`}yGxWGa|_d*rZg3!>x?eGtD4(=aItsgc$yj_Vi<<o-5cBYgDbrq-Tgc`JDNYj@qTqpW2(@(d*@4Mu3@;`&mmN%555~0%LT28"
    "aT**kQU&8j(}nB3o@h%m_4mP_YZ;=`O*_T$9>>s|tBs@Y&ZfPY(YKEFvEyjV3+)o?X~fdA8%+~v!8sUvwZviN!x+Ea+c1QVe(9qd"
    "==TpdT<8Y}#Hqa8V>!4hOWTEGsBXr_ixctx_3ahY?BFo{iGB$37hWBvu42@LaFHSB+TRQ<i@}iAEa}Vq_6_tn^}f1K(KRIhy|-iS"
    "Mql2msXg9pXPDXF7C-5#tf_oF54MDkYLdt|EU-C+(0m&DBV0buYW&GX`{o83KMmgD0{H`U=u9}7*ni&pIM}!Faemo^YxiMNHPA&="
    "&Q>2rp>{d+7sJLjq=@SF@pCX^Ff|#=hvAxR>ZV`%kNkKOuB>`P#`WpbQ)~XuO4u;OrnSHPKr26eo2n2$4z*KRn{aIW*;T*(Lbvou"
    "^ZgK}e`bI#g3PJ?sJS$V>BEOFqrH$eP3=G3`9Dfc9sqTmKgo5iZ*b42QMq~S0xfiwa7AAEe$mh6_r=kXSnfX-wxV!ww9A9;!aIVD"
    "n}|QBFp{bee#V;Iz79=AI{m)NUtX4ZzWG7yI5<2F{=HZVN2}~*vs^rz*TrkL*#VW7>@dq;fGK3~tj!u!OEUV!Yf<3a^D`~p9F~i3"
    "<}0?LUA}z-D7HWh*93nzwxj!76)!>{6w&Mq1R@okwcUfL9ocO5QUKE_GGiLZVpsbEFzFIY^EC)%KFi>0M>mdez^tH&_G~>#usRTz"
    "76!k9T!hG=D_(<1UA$riQJB`<Oi6(mZkiRCJ<7@Z96C1k*f=)X?1fl8Hle)8Rxh+wNn2B_gos$m>RadVXgl~5WXds%vH+h4HE`%("
    "yyj3}<%Ov&L)<ZBB(X&IW~_a80b4nSW=kUF5-YBP?X0$>G*`3of!=)OSQgrrl;!@i<=C+9HY6-N4CbBK;6)#L69+nklMBsw*&#r@"
    "x!F!=NsUc+4B!Ao#*nWRJk+p`oGhUZR~_<VPx}lo$pWrC0_5U#hYxKZhS5^Kdd=3f+DB0XwC^c<u_SBalG4|ahy$%b3NYWW*G`BC"
    "Mbn3tRv>l7&^nxli^+DR-OdqD5D=M?l#kuvMa1WpQJRch!s*27q(ehzEDz_v;AKPe14sPTo)p@<Ksg?YA>Jk18+M8uu0`R9tfw`}"
    "O=xpTRG_wNP_)&U&Ze!S>)0y_hS4QP$e~dukd6-|GYJVX;5%F)&~d;Lv{aFEu>n0NniREx#6*nH;0ijS2%;qe%vc8~rorTe>XN;W"
    "Vwd9JB>srA!O_%<kH9Fde4G0{P{f`a1fQl1h`w3ALu7=Nu`aKPlLBWkl>*OpBLhz{nf$d5;5p;iN@%^^NtnHgQ_(DJ;xE1@@8Fw*"
    "TV6v~xq-FJH;GD#7{vCe`hr8gr`gtWL>Lfqv9x3@^y3oOIuh+oZxJDI_FcBpLUwtQ=%;%QRGqMy<-4D#M9x&(QM{&5uzmTld<1b="
    "(udgng|2Y9_yUV6@JrdB7-Pgi3P^695KZ3V2eX+@13YqI^hK8IAEaJVLLueSkHqhc5uKh30Ar5XSeoNB>iB6wjmWDw2J;|7Q~`j%"
    "!}}y%9zY;@$?&!IWv$DZeMrKP^+rrT3s0P`R(k-kE+9FZlNsxS2ceGx07WDxE{kp8L>d2f%=t4j$sqB@%TWyD_JG-W^nm0@t4ydg"
    "f0SUDaq?sl_KH{n#JyMcBl-moIevNhinx4z6<J;x(6@gJyBa!PfW#}10d)?6SJ4Vk+WmJ`ha^j2Hcej0+Q|fxdh&eEz8fGE_$US#"
    "v;3T%Bkw26<Z?2FELvW0BKBihi(0HHC&U0GTdJ^mF%O?Cd~mPuj0n7Af)9Ya_Q7xt>Wny)r(!!nJTF)xYf^cij*#k~8MntUjmlAl"
    "@UUaR>6=8fr%}oP>_eGP+>^@%Q*rn!gpe`_I0jKSy&`5ez-lUPE3e!U7I88mE*^zQA%rM(EreXYuHi$984seFZX!$Ls-(M#fuLfw"
    "az_k1IcRXR*V|zTXO6+hD0YBF!xk)Mno^S0Oqit{s?@Xarj!?#XE(!fkq>4dtYdDZuWKHR*z6$aSvZ+PMK%*+&ku5`X9)GIS{E|O"
    "KC0;B959Y-NNa$mi6ZHdZiQ0}e~+UbDyhblz~<YT!rolri5y4AS&mLoJ4U(0&`87;{8dk7Lc|rUj5EP}r(#i9B7%wx(c_Vx_Oa&3"
    "xPMT*1J0aOS^@|YlpzS;cn>b8@QnaxsD#x)c?uT|C^QiQP?QEB90i1#uzFN#W#~o+JK4--DMC>huB<vPT?gCi<f%oG2!JIhB7wNp"
    "$rL|}p#eu3u58;S#8Ge~C>53{d^v3tg0Mvzt@-_%zF@;WpcAnwe>zdX<*Fs)6~lOwSVV97a-vEwsJ5!$;sY5j{E811wba)Vu>j`y"
    "T?Kk?Iz5^(TOO>knkvUuj=q9~QXqDS0;RW=w4!x7if+*<2SF4?DFhaWgrUv-OgxLR38gl5;$5+sm!}ob5Jw3l(zd{LaitG4I1Ql{"
    "y90W}9EnjVj)C~BonpSJL?8&HNm3c>Vk7ZNV9%m5mIQHlP{U*1qwvx1h{Y%*PimHUY)S&aD<olLuft481BV>~BT-J{M1gxDki0R~"
    "0^A{CF@Qu05dMv0=>~5g{YkMKt3oB_3lBVpuCwA|=K(LAtpFAsR$W_JRl{hZqZ)CO2cnVa!n083?FFc+^sU7L@uN#)QO-}TMh*pf"
    "6h`s{lNp1?0nXz1<%kQHt3w;a79SN*J`)IEaJBl@hjQ@X3r6XU@Cdem-!z=eFF0)BQ^k!}-qV}r6up;irch(MU^Qmx6p}9R;UtFX"
    "Pmg@!&s`WKdEraTTJx<vb9Tldo$}L}hjxhI9o7oHsGgol%_R9Acj!Cviq?)27<d^TEl?g7U~!a!BjcB-L<*KS&Y5R^l)m6is=SQs"
    "CK)4n^yGrmy9AWRAoN7>d`44@D+5J(yZM7sSHVdakFY{^(|EKJkZ>CgoCpO{8EphW>1&1056GJzKwR9zjvBeqgCH$x8y`p2SmVdB"
    "(UdB9F7v>Plwn1tknb4J@VQuN?M<$=l|rd?bDh)TMI-m$B0}M~Hn1`88R3$O1bOR?5}LZ(z<gr&fZ{vt0c=u0*`|>+fN0ZFU06%V"
    "Zqb8|Vw;2|8{tkn`(H0pI)`is-{v*~EWPvRvz7AzSqmF960}OqHmScLKx1w=vFPXvbN<JnAsN4XNJSh6sRRFV(Xkcy%pL_Koi$t{"
    "s8)?ObnkZKh6NfLojg_vX$S~|Kl{!$Y_qC7TG5l6Nd`u1gUUd;j7N!$G}yb2y@i<Uy(`r^7@DB@q4#Go&7SQx&jm^7h1Swbi&J-M"
    "KCA)BtfkoLhuOe;%H}so`+rU@!hzMt{+w8kXsp<h?G`K!RzzBHi-jr!SF$7HljEv^J7k-8WK1+U*s;-=H@G&uA$;V(e6%WOa8h2%"
    "mZ`eTwuy2dzD0><(Y6}p`2QesW04Ch>HU-%n$YlZdU^OaM@;Z9Q33&T^)O*>4M7DclemohqH}@2N@`>*h5lS=CaiCyv_h<ED-_pL"
    "o78;LN#RY)A$cpx_bFB8FU#~#BDwV_cL*l9{ewG;WTY?@2tq-wOwm-{Mq2@t1f^laALL1g7LZ_wut|gmpU84j1@kN}WBA?}dg+lc"
    "hN~O|^9d+3qSO(n`A6GaM1?^7(uR5A)z8sXTLEyecP+M6o<CY_96E)Ne^IQ2)_B0pH!n(Otd9Yu#DBR-mo$Th+~f789lAMefsm?Y"
    "{~*!}8nooeoe=8n!iY0slZ6t@2+N*2y9!h9ew}C^XHITu$zzQ2<%8e7j_B^#A}9laUonET2f(^Z|F6pBlU(eUamw@K)vD)@*C0`O"
    "5`9c(ggcn%guWloo_f8feZms)CVdJ`12=l<h$*U$2~-J5Z;$4^S;S3w{!k5dlhG?(b;^Wu`oC(3nOmPY`^sWL2Uk&WYI<sIsckTx"
    "04RFqMyQH@V2riJ`rZGSSUq#+)1+RIM2SqmqxesCNs(Hf4gaG{mh^gl&;J-AFrFkp-GY>bbNPTir*ss7zDj5ZT(Y_G|8pNRrI%PJ"
    "p>GUedDCepRbEp{%#D;p@I@Si)^by+RH`Tknws>46hT({Ro~0XSjxGnpS4fW*qPxc?X?JF!z?P>%`QQ><Z7?f%x|FsQs*3IN<1-t"
    "-w)nD2xaT%&maE-?VDx&"
)
# End packed data
WEIGHTS, RULES, PHRASES, BLOCKS, POLITE, ATTACK = json.loads(zlib.decompress(base64.b85decode(DATA)))
PATTERNS = {key: re.compile(r"\b(?:" + rule + r")\b") for key, rule in RULES.items()}


def evidence(text):
    normalized = " ".join(text.casefold().replace("’", "'").split())
    hits = {}
    for name, pattern in PATTERNS.items():
        for match in pattern.finditer(normalized):
            prefix = normalized[:match.start()]
            if name == "attack" and re.search(r"\b(?:not|aren't|isn't|never)(?: an?| such an?)? $", prefix):
                continue
            hits[name] = match.group()
            break
    return hits


def score(hits, weights):
    return sum(weight for name, weight in zip(RULES, weights) if name in hits)


def label(value):
    return "friendly" if value > 0 else "hostile" if value < 0 else "neutral"


def baseline(text):
    hits = evidence(text)
    value = score(hits, WEIGHTS)
    return {"label": label(value), "score": value, "evidence": hits}


def features(text):
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?|[!?.:,;]+", text.casefold().replace("’", "'"))
    words = ["^", *tokens, "$"]
    cues = set(tokens)
    for n in (2, 3):
        cues.update(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))
    return cues


def points(cues, weights):
    return sum(weights.get(cue, 0) for cue in cues)


def band(value, thresholds):
    low, high = thresholds
    return -1 if value < low else 1 if value > high else 0


def predict(text, model):
    return band(points(features(text), model["weights"]), model["thresholds"])


def politeness(text, model=POLITE):
    weights = model["weights"]
    hits = {c: weights[c] for c in sorted(features(text)) if c in weights}
    value = sum(hits.values())
    thresholds = model["thresholds"]
    label = {-1: "impolite", 0: "neutral", 1: "polite"}[band(value, thresholds)]
    return {"label": label, "score": value, "thresholds": thresholds, "evidence": hits}


def phrase_vote(text):
    votes = {}
    for clause in re.split(r"[^\w' \t]+", text):
        words = clause.split()
        i = 0
        while i < len(words):
            for n in range(min(4, len(words) - i), 0, -1):
                key = " ".join(words[i:i + n])
                if key in PHRASES:
                    if not i or "before=" + words[i - 1] not in BLOCKS:
                        votes[PHRASES[key]] = key
                    i += n
                    break
            else:
                i += 1
    if len(votes) == 1:
        return votes.popitem()


def attack_hits(cues):
    return {c: ATTACK["weights"][c] for c in sorted(cues & ATTACK["weights"].keys())}


def attack(text):
    hits = attack_hits(features(text))
    value = sum(hits.values())
    cut = ATTACK["threshold"]
    return {"label": "attack" if value >= cut else "no_attack", "score": value,
            "threshold": cut, "evidence": hits}


def analyze(text, explain=False):
    # Ignore attributed speech and local negations before scoring the speaker.
    text = re.sub(r'"[^"\n]*"|“[^”\n]*”', " . ", text.casefold().replace("’", "'"))
    text = re.sub(r"\b(?:not|\w+n't|never)\s+(?:(?:an?|so|really|such)\s+){0,2}\w+", " . ", text)
    result = baseline(text)
    cues = features(text)
    hits = attack_hits(cues)
    risk = sum(hits.values())
    polite = points(cues, POLITE["weights"])
    peak, threshold = ATTACK["gate"]
    direct = risk >= threshold and max(hits.values(), default=0) >= peak
    if direct and "attack" not in result["evidence"]:
        result = {"label": "hostile", "score": -1, "evidence": {"direct": max(hits, key=hits.get)}}
    elif result["score"] == 0:
        vote = phrase_vote(text)
        if vote:
            name, phrase = vote
            result = {"label": name, "score": 1 if name == "friendly" else -1, "evidence": {"phrase": phrase}}
        elif polite > POLITE["thresholds"][1]:
            result = {"label": "friendly", "score": 1, "evidence": {"politeness": polite}}
    if explain:
        result["details"] = {"attack": risk, "attack_cues": hits, "gate": ATTACK["gate"],
                             "politeness": polite, "polite_cues": {k: v for k, v in POLITE["weights"].items() if k in cues}}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--explain", action="store_true", help="Include learned cue weights")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--attack", action="store_true", help="Detect attack language, including quotes")
    mode.add_argument("--politeness", action="store_true", help="Score request politeness only")
    parser.add_argument("text")
    args = parser.parse_args()
    if args.politeness or args.attack:
        result = politeness(args.text) if args.politeness else attack(args.text)
        print(json.dumps(result) if args.explain else result["label"])
    else:
        print(json.dumps(analyze(args.text, args.explain)))
