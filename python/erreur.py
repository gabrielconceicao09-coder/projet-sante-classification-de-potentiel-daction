import numpy as np
from scipy.optimize import linear_sum_assignment


def erreur_detect(Tspike_first_sample, spike_peak, labels):  #T pr toutes les grandeurs réelles 
    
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
            spike_detected[i]=-(i+1)     #spike_detected[i]=-(i+1)<0 si le spike n'est pas détecté (faux négatif)
            
    erreur_detection=1-detect/Tnb_spike
    faux_pos=nb_spike-Tnb_spike+faux_neg
    
    
    associes = set(j for j in spike_detected.values() if j >= 0)   # spikes détectés qui ont un vrai spike

    faux_pos_par_cluster = [0 for _ in range(int(max(labels)) + 1)]
    for j in range(nb_spike):
        if j not in associes:
            faux_pos_par_cluster[int(labels[j])] += 1
    
    return(erreur_detection, faux_neg, faux_pos, spike_detected, faux_pos_par_cluster)






def erreur_detect_dicho(Tspike_first_sample, spike_peak, labels):  #T pr toutes les grandeurs réelles 
    
    faux_neg=0
    Tnb_spike=len(Tspike_first_sample)
    nb_spike=len(spike_peak)
    
    spike_detected={}  #dict qui fait correspondre l'indice du spike du fichier ground truth à l'indice du spike dans les spikes détectés
    detect=0
    tolerance=36 #36 pts soit 1.5ms
    
    
    T=np.asarray(Tspike_first_sample).ravel().astype(int)   
    P=np.asarray(spike_peak).ravel().astype(int)            # doit être trié, on le vérifie la ligne d'en dessous
    assert np.all(np.diff(P) >= 0)
    premiers=np.searchsorted(P, T-tolerance)                # recherche dichotomique dans spike-peak avec la tolérance définie pour trouver directement le candidat si il y en a un 
    
    for i in range (Tnb_spike):
        
        j=int(premiers[i])                               
        
        if j<nb_spike and P[j]<=T[i]+tolerance :  
                detect+=1
                spike_detected[i]=j
        
        else : 
            faux_neg+=1
            spike_detected[i]=-(i+1)     #spike_detected[i]=-(i+1)<0 si le spike n'est pas détecté (faux négatif)
            
    erreur_detection=1-detect/Tnb_spike
    faux_pos=nb_spike-Tnb_spike+faux_neg
    
    
    associes = set(j for j in spike_detected.values() if j >= 0)   # spikes détectés qui ont un vrai spike

    faux_pos_par_cluster = [0 for _ in range(int(max(labels)) + 1)]
    for j in range(nb_spike):
        if j not in associes:
            faux_pos_par_cluster[int(labels[j])] += 1
    
    return(erreur_detection, faux_neg, faux_pos, spike_detected, faux_pos_par_cluster)





def regroupement_cluster(spike_detected, Tspike_first_sample, spike_peak, Tlabels, labels): 
    
    Td=max(Tlabels+1)            #construction de listes de listes la sous-liste d'indice i donne les spike_first_sample du cluster i (respectivement du Tcluster i), sans prise en compte des faux positifs ni des faux négatifs
    d=max(labels+1)
    l=len(spike_detected)
    
    Tclusters = [[] for _ in range(int(Td))]
    clusters = [[] for _ in range(int(d))]   
    
    for i in range(l):
        
        if spike_detected[i]>=0:           #si le spike n'est pas un faux négatif 
             
            Tclusters[Tlabels[i]].append(Tspike_first_sample[i])                #ajout du pts dans la liste du vrai label correspondant 
            
            clusters[labels[spike_detected[i]]].append(Tspike_first_sample[i])      #ajout du pts dans la liste du label calculé par les Kmoy correspondant
 
        else : 
            Tclusters[Tlabels[i]].append(Tspike_first_sample[i])                #ajout du faux négatif dans la liste du vrai label correspondant 

            
    return (clusters, Tclusters)


#%% méthode 1 pour quantifier l'erreur : proportion commune entre Clust et Tclust (faut-il prendre en compte les faux positifs ?)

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
   
    
   
   
#%% méthode 2 pour quantifier l'erreur 
 

def proportion_commune_rappel(Tclust, clust):   #Pourcentage d'éléments de Tclust qui sont aussi dans clust (rappel)
    b = set(clust)             # test d'appartenance rapide
    return 100 * sum(x in b for x in Tclust) / len(Tclust)

def proportion_commune_purete(Tclust, clust, nb_faux_pos):   #Pourcentage d'éléments de clust qui sont aussi dans Tclust (pureté)
    b = set(Tclust)             # test d'appartenance rapide
    return 100 * sum(x in b for x in clust) / (len(clust)+nb_faux_pos)




def nb_hit(Tclust, clust, label_clust_multi, faux_pos_par_cluster): #fct qui renvoie le nombre de hits parmis les clusters trouvés, ainsi que le nombre de faux positifs 
    L=len(Tclust)
    l=len(clust)
    
    unites = [i for i in range(L) if i != label_clust_multi]
    non_vides = [j for j in range(l)]
    
    
    ressemblance_purete=np.full((len(unites),l),-1, dtype=float)  #on supprime le cluster multi unitaire
    ressemblance_rappel=np.full((len(unites),l),-1, dtype=float)

    
    for a,i in enumerate(unites): #on parcourt les Tcluster sans le Tcluster multi unitaire afin de ne pas le compter en hit si on l'affecte
        for j in range(l):
                ressemblance_purete[a,j]=round(proportion_commune_purete(Tclust[i], clust[j], faux_pos_par_cluster[j]),4)  
                ressemblance_rappel[a,j]=round(proportion_commune_rappel(Tclust[i], clust[j]),4)
    
    # Algorithme hongrois : on maximise la ressemblance, donc on minimise son opposé
    lignes, colonnes = linear_sum_assignment(-ressemblance_purete)
    
    affectations = list(zip(lignes.tolist(), colonnes.tolist())) #pour l'affectation, on considère qu'un cluster est affecté à un Tcluster si la proportion de Clust avec Tclust est importante
    err_purete = [round(100 - ressemblance_purete[i, j], 4) for i, j in affectations]
    err_rappel = [round(100 - ressemblance_rappel[i, j], 4) for i, j in affectations]
   
    
    nb_hits=0
    multi_unit=0
    faux_pos=0
    
    clusters_hits=[]
    k=len(err_purete)
    for i in range(k):  #on parcourt les clusters affectés 
        
        if err_purete[i]<50 and err_rappel[i]<=50:
            nb_hits+=1 
            clusters_hits.append(non_vides[affectations[i][1]]) #non_vide[affectations[k][1]] désigne l'indice réel du cluster 
                         
        
    for j in non_vides:              # tous les clusters qui ne sont pas des hits
        if j in clusters_hits:
            continue
        if proportion_commune_purete(Tclust[label_clust_multi], clust[j],faux_pos_par_cluster[j]) >= 50:    #erreur pour vérifier qu'un cluster n'est pas composé d'au moins 50% de spikes multi unitaires 
            multi_unit += 1
        else:
            faux_pos += 1
            
    nb_missed=(len(Tclust)-1)-nb_hits   #on regarde le nombre de Tclusters (excepté celui multi unitaire) manqués  
            
    return(nb_hits, multi_unit, faux_pos, nb_missed)    
    
