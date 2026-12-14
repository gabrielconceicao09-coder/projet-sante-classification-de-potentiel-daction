import numpy as np
from scipy.optimize import linear_sum_assignment


def erreur_detect(Tspike_first_sample, spike_peak):  #T pr toutes les grandeurs réelles 
    
    faux_neg=0
    Tnb_spike=len(Tspike_first_sample)
    nb_spike=len(spike_peak)
    
    spike_detected={}  #dict qui fait correspondre l'indice du spike du fichier ground truth à l'indice du spike dans les spikes détectés
    detect=0
    tolerance=36 #36 pts soit 1.5ms
    
    
    for i in range (Tnb_spike):
        
        booldetect=0
        
        for j in range(nb_spike):
            
            if np.abs(Tspike_first_sample[i]-spike_peak[j])<=tolerance : #on vérifie que le spike soit détecté
                detect+=1
                booldetect=1
                spike_detected[i]=j
                break
       
        if booldetect==0 : 
            faux_neg+=1
            spike_detected[i]=-1     #spike_detected[i]=-1 si le spike n'est pas détecté 
            
    erreur_detection=1-detect/Tnb_spike
    
    faux_pos=nb_spike-Tnb_spike+faux_neg
    
    return(erreur_detection, faux_neg, faux_pos, spike_detected)



def regroupement_cluster(spike_detected, Tspike_first_sample, spike_peak, Tlabels, labels): 
    
    Td=max(Tlabels+1)            #construction de deux dictionnaires clés=cluster, attribus=liste des spikes, sans prise en compte des faux positifs ni des faux négatifs
    d=max(labels+1)
    l=len(spike_detected)
    
    Tclusters = [[] for _ in range(int(Td))]
    clusters = [[] for _ in range(int(d))]   
    
    for i in range(l):
        
        if spike_detected[i]!=-1:           #si le spike n'est pas un faux négatif 
             
            Tclusters[Tlabels[i]].append(Tspike_first_sample[i])                #ajout du pts dans la liste du vrai label correspondant 
            
            clusters[labels[spike_detected[i]]].append(Tspike_first_sample[i])      #ajout du pts dans la liste du label calculé par les Kmoy correspondant

        
    return (clusters, Tclusters)



def proportion_commune(Tclust, clust):   #Pourcentage d'éléments de clust qui sont aussi dans Tclust
    b = set(Tclust)             # test d'appartenance rapide
    return 100 * sum(x in b for x in clust) / len(clust)


def proportion_commune_Jaccard(Tclust, clust): #Indice de Jaccard entre a et b, en pourcentage Jaccard = |A ∩ B| / |A ∪ B|
    sa, sb = set(Tclust), set(clust)
    union = sa | sb
    if not union:          # les deux clusters sont vides
        return 0.0
    return 100 * len(sa & sb) / len(union)


def erreur_cluster_Jaccard (Tclust, clust): #on veut comparer chaque cluster entre l'expérience et le ground truth, mais ils n'ont pas forcément le même indice 
    L=len(Tclust)
    l=len(clust)
    err=[-1 for _ in range(l)]
    ressemblance=np.full((L,l),-1, dtype=float)
    
    for i in range(L): #on parcourt les Tcluster 
        for j in range(l):
                ressemblance[i,j]=round(proportion_commune_Jaccard(Tclust[i], clust[j]),2)

    
    # Algorithme hongrois : on maximise la ressemblance, donc on minimise son opposé
    lignes, colonnes = linear_sum_assignment(-ressemblance)
    
    affectations = list(zip(lignes.tolist(), colonnes.tolist()))
    err = [round(100 - ressemblance[i, j], 2) for i, j in affectations]
    err_moyenne = sum(err) / len(err) if err else 0.0
    
    return affectations, err, err_moyenne, ressemblance



def erreur_cluster (Tclust, clust): #on veut comparer chaque cluster entre l'expérience et le ground truth, mais ils n'ont pas forcément le même indice 
       L=len(Tclust)
       l=len(clust)
       err=[-1 for _ in range(l)]
       ressemblance=np.full((L,l),-1, dtype=float)
       
       for i in range(L): #on parcourt les Tcluster 
           for j in range(l):
                   ressemblance[i,j]=round(proportion_commune(Tclust[i], clust[j]),2)

       
       # Algorithme hongrois : on maximise la ressemblance, donc on minimise son opposé
       lignes, colonnes = linear_sum_assignment(-ressemblance)
       
       affectations = list(zip(lignes.tolist(), colonnes.tolist()))
       err = [round(100 - ressemblance[i, j], 2) for i, j in affectations]
       err_moyenne = sum(err) / len(err) if err else 0.0
       
       return affectations, err, err_moyenne, ressemblance   

 
