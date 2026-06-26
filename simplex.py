import re
import random
import numpy as np

# -----------------------------
# Extrai coeficientes (ex: 2x + 3y)
# -----------------------------
def parse_equation(equation, variaveis):
    coef_dict = {var: 0 for var in variaveis}

    termos = re.findall(
        r'([+-]?\s*(?:\d+(?:\.\d*)?|\.\d+)?)\s*([a-zA-Z])',
        equation
    )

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


def sortear_base_valida(A, b, max_tentativas=500):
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
# Verificar FASE 1 !!!
# -----------------------------

def verificar_necessidade_fase1(A, b, sinais):
    A_novo = []
    b_novo = []
    sinais_novos = []

    for i in range(len(A)):
        linha = A[i].copy()
        bi = b[i]
        sinal = sinais[i]

        if bi < 0:
            linha = [-coef for coef in linha]
            bi = -bi

            # Inverte o sinal
            if sinal == "<=":
                sinal = ">="
            elif sinal == ">=":
                sinal = "<="
            # "=" continua "="

        A_novo.append(linha)
        b_novo.append(bi)
        sinais_novos.append(sinal)

    precisa_fase1 = any(s in [">=", "="] for s in sinais_novos)

    return A_novo, b_novo, sinais_novos, precisa_fase1

# -----------------------------
# FASE 1 !!!
# -----------------------------

def montar_fase1(A_padrao, b):
    m = len(A_padrao)        # número de restrições
    n = len(A_padrao[0])     # variáveis atuais: originais + folgas/excessos

    A_fase1 = []

    for i in range(m):
        linha = A_padrao[i].copy()

        artificiais = [0] * m
        artificiais[i] = 1

        linha.extend(artificiais)
        A_fase1.append(linha)
        
    C_fase1 = [0] * n + [1] * m

    # base inicial = artificiais
    base = list(range(n, n + m))

    # não-base = variáveis antigas
    nao_base = list(range(n))

    return A_fase1, C_fase1, base, nao_base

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
    tipo, vars_nomes, C_orig, A_orig, b_vetor, sinais = ler_problema("problema24.txt")

    A_orig, b_vetor, sinais, precisa_fase1 = verificar_necessidade_fase1(
        A_orig,
        b_vetor,
        sinais
    )

    A_padrao, n_extras = adicionar_folgas(A_orig, sinais)

    C_completo = C_orig + [0] * n_extras

    print(f"Variáveis do sistema: {vars_nomes} + {n_extras} folgas/excessos")

    try:
        if precisa_fase1:
            print("\nExecutando Fase I...")

            A_fase1, C_fase1, base_inicial, nao_base_inicial = montar_fase1(
                A_padrao,
                b_vetor
            )

            solucao_fase1, base_fase1 = fase2(
                A_fase1,
                b_vetor,
                C_fase1,
                base_inicial,
                nao_base_inicial
            )

            if solucao_fase1 is None:
                print("Problema original infactível.")
                exit()

            total_vars_fase1 = len(C_fase1)
            x_fase1 = np.zeros(total_vars_fase1)

            for i, idx in enumerate(base_fase1):
                x_fase1[idx] = solucao_fase1[i]

            valor_fase1 = np.dot(C_fase1, x_fase1)

            print("\nValor ótimo da Fase I:", valor_fase1)

            if valor_fase1 > 1e-9:
                print("Problema original infactível.")
                exit()

            n_vars_sem_artificiais = len(C_completo)

            # Remove as variáveis artificiais das não-básicas
            base_inicial = [idx for idx in base_fase1 if idx < n_vars_sem_artificiais]

            # Se a base ficou menor que o número de restrições, tenta completar com variáveis reais
            for i in range(n_vars_sem_artificiais):
                if i not in base_inicial and len(base_inicial) < len(b_vetor):
                    tentativa_base = base_inicial + [i]

                    if len(tentativa_base) == len(b_vetor):
                        B_teste = np.array(A_padrao)[:, tentativa_base]

                        if abs(np.linalg.det(B_teste)) > 1e-9:
                            base_inicial = tentativa_base
                            break

            if len(base_inicial) < len(b_vetor):
                print("Não foi possível montar uma base sem artificiais.")
                print("Problema original pode ser infactível ou ter restrição redundante.")
                exit()

            nao_base_inicial = [
                i for i in range(n_vars_sem_artificiais)
                if i not in base_inicial
]

            nao_base_inicial = [
                i for i in range(n_vars_sem_artificiais)
                if i not in base_inicial
            ]

            print("\nFase I concluída. Indo para Fase II...")

        else:
            print("\nNão precisa de Fase I. Indo direto para Fase II...")

            res_base = sortear_base_valida(A_padrao, b_vetor)
            base_inicial = res_base["base"]
            nao_base_inicial = res_base["nao_base"]

        solucao_final, indices_base = fase2(
            A_padrao,
            b_vetor,
            C_completo,
            base_inicial,
            nao_base_inicial
        )

        if solucao_final is not None:
            print("\n" + "="*30)
            print("RESULTADO FINAL")
            print("="*30)

            total_vars = len(C_completo)
            x_full = np.zeros(total_vars)

            for i, idx in enumerate(indices_base):
                x_full[idx] = solucao_final[i]

            for i, nome in enumerate(vars_nomes):
                print(f"{nome} = {x_full[i]:.4f}")

            z_final = np.dot(C_completo, x_full)

            if tipo == "max":
                z_final = -z_final

            print(f"Valor de Z ({tipo.upper()}): {z_final:.4f}")

    except ValueError as e:
        print(f"Erro: {e}")