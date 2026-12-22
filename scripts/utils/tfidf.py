import math
import re

def get_word_freqs(rows):
    word_freqs = {}
    text = " ".join(list(rows))
    for word in text.split(" "):
        word = re.sub(r"[.:,;!?/]", "", word.lower())
        if word in word_freqs:
            word_freqs[word] += 1
        else:
            word_freqs[word] = 1
    return word_freqs

# based on https://github.com/mayank408/TFIDF/blob/master/TFIDF.ipynb
def computeTF(wordDict, bow):
    tfDict = {}
    bowCount = len(bow)
    for word, count in wordDict.items():
        tfDict[word] = count/float(bowCount)
    return tfDict

def computeIDF(docList):
    idfDict = {}
    N = len(docList)
    
    idfDict = dict.fromkeys(docList[0].keys(), 0)
    for doc in docList:
        for word, val in doc.items():
            if val > 0:
                if word in idfDict: # added if
                    idfDict[word] += 1
                else: # added else
                    idfDict[word] = 1
    
    for word, val in idfDict.items():
        if val != 0: # added if to prevent zero division error
            idfDict[word] = math.log10(N / float(val))
        
    return idfDict 

def computeTFIDF(tfBow, idfs):
    tfidf = {}
    for word, val in tfBow.items():
        if word in idfs: # added if
            tfidf[word] = val*idfs[word]
    return tfidf