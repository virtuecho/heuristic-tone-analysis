import re
def predict(t):s=re.search;return s('idiot|stupid|shut up|jerk|hate',t,2)and'hostile'or s('please|thank|nice|good',t,2)and'friendly'or'neutral'
