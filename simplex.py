import re
import random
import numpy as np

# -----------------------------
# Extrai coeficientes (ex: 2x + 3y)
# -----------------------------
def parse_equation(equation, variaveis):
    coef_dict = {var: 0 for var in variaveis}

    termos = re.findall(r'([+-]?\s*\d*)([a-zA-Z])', equation)

    for coef, var in termos:
        coef = coef.replace(" ", "")

        if coef in ["", "+"]:
            valor = 1
        elif coef == "-":
            valor = -1
        else:
            valor = float(coef)

        coef_dict[var] = valor

    return [coef_dict[var] for var in variaveis]


# -----------------------------
# Lê o problema do arquivo
# -----------------------------
def ler_problema(nome_arquivo):
    with open(nome_arquivo, 'r') as f:
        linhas = [l.strip() for l in f if l.strip()]

    # Função objetivo
    primeira = linhas[0]
    tipo = "max" if "max" in primeira.lower() else "min"

    func_part = primeira.split("=")[1]

    # Detecta variáveis automaticamente
    variaveis = sorted(set(re.findall(r'[a-zA-Z]', func_part)))

    C = parse_equation(func_part, variaveis)

    # Converter max em min (multiplica por -1)
    if tipo == "max":
        C = [-c for c in C]

    # Restrições
    A = []
    B = []
    sinais = []

    for linha in linhas[1:]:
        if "<=" in linha:
            left, right = linha.split("<=")
            sinal = "<="
        elif ">=" in linha:
            left, right = linha.split(">=")
            sinal = ">="
        elif "=" in linha:
            left, right = linha.split("=")
            sinal = "="

        coef = parse_equation(left, variaveis)
        b = float(right.strip())

        A.append(coef)
        B.append(b)
        sinais.append(sinal)

    return tipo, variaveis, C, A, B, sinais


# -----------------------------
# Adiciona folgas e excessos
# -----------------------------
def adicionar_folgas(A, sinais):
    A_novo = []
    n_restricoes = len(A)
    total_extra = sum(1 for s in sinais if s in ["<=", ">="])

    for i in range(n_restricoes):
        linha = A[i].copy()
        extras = [0] * total_extra
        
        # Encontra a posição correta para colocar o 1 ou -1
        pos = 0
        for j in range(n_restricoes):
            if sinais[j] in ["<=", ">="]:
                if i == j:
                    if sinais[j] == "<=":
                        extras[pos] = 1   # folga
                    elif sinais[j] == ">=":
                        extras[pos] = -1  # excesso
                pos += 1
        
        linha.extend(extras)
        A_novo.append(linha)

    return A_novo, total_extra


def sortear_base_valida(A, b, max_tentativas=500): # Adicione 'b' aqui
    num_linhas = len(A)
    num_colunas = len(A[0])
    A_np = np.array(A)
    b_np = np.array(b)

    for _ in range(max_tentativas):
        base = sorted(random.sample(range(num_colunas), num_linhas))
        B_mat = A_np[:, base]

        if abs(np.linalg.det(B_mat)) > 1e-6:
            xB = np.linalg.solve(B_mat, b_np)
            if np.all(xB >= -1e-9):
                nao_base = [i for i in range(num_colunas) if i not in base]
                return {"base": base, "nao_base": nao_base, "det": np.linalg.det(B_mat)}
    
    raise ValueError("Não foi possível encontrar uma base VIÁVEL e válida.")

# -----------------------------
# FASE 2 !!!
# -----------------------------

def fase2(A, b, c, base, nao_base):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    iteracao = 0

    while True:
        print("\n" + "="*50)
        print(f"Iteração {iteracao}")
        print("="*50)

        # Matrizes da base e não-base
        B_atual = A[:, base]
        N_atual = A[:, nao_base]

        cB = c[base]
        cN = c[nao_base]

        print("\nBase:", base)
        print("Não-base:", nao_base)

        print("\nB =")
        print(B_atual)

        print("\nN =")
        print(N_atual)

        print("\ncB =", cB)
        print("cN =", cN)

        # Solução básica
        xB = np.linalg.solve(B_atual, b)

        print("\nxb =")
        print(xB)

        # Lambda
        lmbda = np.linalg.solve(B_atual.T, cB)

        print("\nlambda =")
        print(lmbda)

        # Custos reduzidos
        custos_relativos = cN - np.dot(lmbda, N_atual)

        print("\nCustos reduzidos =")
        print(custos_relativos)

        # Variável que entra
        idx_entra_na_nao_base = np.argmin(custos_relativos)
        c_k = custos_relativos[idx_entra_na_nao_base]

        if c_k >= -1e-9:
            print("\nSolução ótima encontrada.")
            return xB, base

        var_entra = nao_base[idx_entra_na_nao_base]

        print(f"\nEntra: x{var_entra}")

        # Direção
        coluna_entra_A = N_atual[:, idx_entra_na_nao_base]

        y = np.linalg.solve(B_atual, coluna_entra_A)

        print("\ny =")
        print(y)

        # Teste de ilimitado
        if np.all(y <= 1e-9):
            print("\nProblema ilimitado.")
            return None, None

        # Teste da razão
        limites = []

        print("\nRazões:")

        for i in range(len(y)):
            if y[i] > 1e-9:
                razao = xB[i] / y[i]
                limites.append(razao)

                print(f"{xB[i]} / {y[i]} = {razao}")

            else:
                limites.append(float('inf'))
                print("inf")

        idx_sai_da_base = np.argmin(limites)

        var_sai = base[idx_sai_da_base]

        print(f"\nSai: x{var_sai}")

        # Atualiza base
        base[idx_sai_da_base] = var_entra
        nao_base[idx_entra_na_nao_base] = var_sai

        print("\nNova base:", base)

        iteracao += 1
# -----------------------------
# EXECUÇÃO
# -----------------------------
if __name__ == "__main__":
    # carregar os dados do problema
    tipo, vars_nomes, C_orig, A_orig, b_vetor, sinais = ler_problema("problema.txt")

    # adicionar as variáveis de folga
    A_final, n_extras = adicionar_folgas(A_orig, sinais)

    # ajustar o vetor C para conter os custos adicionais
    C_completo = C_orig + [0] * n_extras

    print(f"Variáveis do sistema: {vars_nomes} + {n_extras} folgas/excessos")

    # buscando base válida
    try:
        res_base = sortear_base_valida(A_final, b_vetor)
        base_inicial = res_base["base"]
        nao_base_inicial = res_base["nao_base"]

        # Inicia a fase 2
        solucao_final, indices_base = fase2(
            A_final, 
            b_vetor, 
            C_completo, 
            base_inicial, 
            nao_base_inicial
        )

        # resultado final
        if solucao_final is not None:
            print("\n" + "="*30)
            print("RESULTADO FINAL")
            print("="*30)
            
            # Criar um vetor com todas as variáveis (iniciando em zero)
            total_vars = len(C_completo)
            x_full = np.zeros(total_vars)
            
            for i, idx in enumerate(indices_base):
                x_full[idx] = solucao_final[i]
            
            # Mostra o valor das variáveis originais
            for i, nome in enumerate(vars_nomes):
                print(f"{nome} = {x_full[i]:.4f}")
            
            z_final = np.dot(C_completo, x_full)
            if tipo == "max":
                z_final = -z_final
            print(f"Valor de Z ({tipo.upper()}): {z_final:.4f}")
            
    except ValueError as e:
        print(f"Erro ao buscar base: {e}")