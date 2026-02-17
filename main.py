import math

transitionsProbs = {}
observationProbs = {}

# get from raw text data
def getTransitionProbs():
    count = {}
    prevChar = " "
    with open("data.txt") as f:
        for line in f:
            for char in line:
                char = char.lower()
                if prevChar not in count:
                    count[prevChar] = {}
                if char not in count[prevChar]:
                    count[prevChar][char] = 0
                count[prevChar][char] += 1
                prevChar = char
    
    for (prevChar, nextChars) in count.items():
        total = sum(nextChars.values())
        transitionsProbs[prevChar] = {char: count / total for char, count in nextChars.items()}


# get straight from bigram daata
def getTransitionProbsBigrams():
    count = {}
    with open("bigrams.txt") as f:
        for line in f:
            bigram, size = line.strip().split()
            size = int(size)
            prevChar, nextChar = bigram[0].lower(), bigram[1].lower()
            if prevChar not in count:
                count[prevChar] = {}
            count[prevChar][nextChar] = size
    
        for (prevChar, nextChars) in count.items():
            total = sum(nextChars.values())
            transitionsProbs[prevChar] = {char: count / total for char, count in nextChars.items()}
    
    transitionsProbs[' '] = {char: 1 / len(transitionsProbs) for char in transitionsProbs.keys()} # uniform distribution for start state

def getObservervationProbs():
    coordMap = {'q': (0, 0), 'w': (0, 1), 'e': (0, 2), 'r': (0, 3), 't': (0, 4), 'y': (0, 5), 'u': (0, 6), 'i': (0, 7), 'o': (0, 8), 'p': (0, 9), '{': (0, 10), '}': (0, 11),
                 'a': (1, 0.2), 's': (1, 1.2), 'd': (1, 2.2), 'f': (1, 3.2), 'g': (1, 4.2), 'h': (1, 5.2), 'j': (1, 6.2), 'k': (1, 7.2), 'l': (1, 8.2), ';': (1, 9.2), "'": (1, 10.2),
                 'z': (2, 0.8), 'x': (2, 1.8), 'c': (2, 2.8), 'v': (2, 3.8), 'b': (2, 4.8), 'n': (2, 5.8), 'm': (2, 6.8), ',': (2, 7.8), '.': (2, 8.8), '/':(2, 9.8), 
                 ' ': (3, 5.5)}
    
    sigma = 2.5
    distanceMap = {}
    for char, (x, y) in coordMap.items():
        distanceMap[char] = {}
        rowMap = {}
        for otherChar, (otherX, otherY) in coordMap.items():
            distance = ((x - otherX) ** 2 + (y - otherY) ** 2) ** 0.5
            distanceMap[char][otherChar] = distance

            rowMap[otherChar] = math.exp(-distance / 2 * sigma ** 2)
        
        total = sum(rowMap.values())
        observationProbs[char] = {otherChar: prob / total for otherChar, prob in rowMap.items()}


def forward(word):
    prevDist = {' ': 1.0} # all words start with space
    for char in word:
        newDist = {}
        for prevChar, prevProb in prevDist.items():
            for nextChar, transProb in transitionsProbs.get(prevChar, {}).items():
                obsProb = observationProbs.get(nextChar, {}).get(char, 0)
                newDist[nextChar] = newDist.get(nextChar, 0) +  prevProb * transProb * obsProb

        prevDist = newDist

    return sum(prevDist.values())

def viterbi(word):
    V = [{}]
    path = {}

    for char, transProb in transitionsProbs[' '].items():
        obsProb = observationProbs.get(char, {}).get(word[0], 0)
        V[0][char] = transProb * obsProb
        path[char] = [char]

    for t in range(1, len(word)):
        V.append({})
        newPath = {}
    
        for char in transitionsProbs.keys():
            obsProb = observationProbs.get(char, {}).get(word[t], 0)
            (prob, state) = max([(V[t-1].get(prevChar, 0) * transitionsProbs.get(prevChar, {}).get(char, 0)) * obsProb, prevChar] for prevChar in transitionsProbs.keys())

            V[t][char] = prob
            newPath[char] = path[state] + [char]

        path = newPath
    
    (prob, state) = max([(V[-1].get(char, 0), char) for char in transitionsProbs.keys()])
    return (prob, path[state])

    

def main():
    getTransitionProbsBigrams()
    print("Transition Probabilities:")
    for prevChar, nextChars in transitionsProbs.items():
        print(f"{prevChar}: {nextChars}")
    getObservervationProbs()
    with open("test.txt") as f:
        for line in f:
            word = line.strip().lower()
            viterbiProb, viterbiPath = viterbi(word)
            print(f"Word: {word}, Viterbi Prob: {viterbiProb}, Viterbi Path: {viterbiPath}")


main()