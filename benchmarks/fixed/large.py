import re, sys

def predict(text):
    t = re.sub(r'"[^"]*"|“[^”]*”', ' ', text.lower().replace("’", "'"))
    t = re.sub(r"\b(not|never|\w+n't) (an? |so |very )?\w+", " ", t)
    if re.search(r"\b(shut up|get lost|go away|go to hell|fuck off|screw you|nobody cares|you suck|idiots?|jerks?|morons?|assholes?|liars?|losers?|fools?)\b", t):
        return "hostile"
    if re.search(r"\byou.{0,15}\b(stupid|dumb|pathetic|disgusting|useless|clueless|worthless|ridiculous|ignorant|trash|suck)\b", t):
        return "hostile"
    if re.search(r"\b(thanks?|thank you|please|kindly|sorry|welcome|congrats|congratulations|kudos|bravo|great|excellent|nice|lovely|well done|good job|good point|i appreciate|respectfully|happy to help|could you|would you|glad to)\b", t):
        return "friendly"
    return "neutral"

if __name__ == "__main__":
    print(predict(' '.join(sys.argv[1:])))
