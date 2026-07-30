"""
Solver do Problema do Caixeiro-Viajante (TSP) que venho desenvolvendo como desafio
proposto por meu prof. Sergio Polimante algoritmo genético combinado com
busca local (2-opt e Or-opt) e uma perturbação double-bridge para escapar de ótimos locais.

As rotas aqui são guardadas como arrays numpy de índices de cidade (0..n-1)
em vez de coordenadas soltas. Com isso dá pra pré-computar uma matriz de
distâncias uma única vez e, depois, calcular o fitness só somando valores
já prontos dessa matriz, sem precisar recalcular a raiz quadrada de cada
aresta toda hora.

Os dados do att48 abaixo estão exatamente como no arquivo original da
TSPLIB, e uso a fórmula de distância "ATT" (pseudo-euclidiana) que o benchmark exige.
Assim os resultados batem certinho com o ótimo publicado (10628) e ficam
comparáveis com outros solvers que rodam esse mesmo benchmark por aí.

Fontes dos dados:
https://people.math.sc.edu/Burkardt/datasets/tsp/att48.tsp
https://github.com/mastqe/tsplib/blob/master/att48.tsp
https://github.com/coin-or/jorlib/.../att48.opt.tour
"""

import random
from typing import Callable, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Dados oficiais do benchmark att48 (TSPLIB, Padberg/Rinaldi) -- 48 capitais
# dos EUA. As coordenadas são os inteiros originais do arquivo .tsp.
# ---------------------------------------------------------------------------
ATT48_COORDS: List[Tuple[float, float]] = [
    (6734, 1453), (2233, 10), (5530, 1424), (401, 841), (3082, 1644),
    (7608, 4458), (7573, 3716), (7265, 1268), (6898, 1885), (1112, 2049),
    (5468, 2606), (5989, 2873), (4706, 2674), (4612, 2035), (6347, 2683),
    (6107, 669), (7611, 5184), (7462, 3590), (7732, 4723), (5900, 3561),
    (4483, 3369), (6101, 1110), (5199, 2182), (1633, 2809), (4307, 2322),
    (675, 1006), (7555, 4819), (7541, 3981), (3177, 756), (7352, 4506),
    (7545, 2801), (3245, 3305), (6426, 3173), (4608, 1198), (23, 2216),
    (7248, 3779), (7762, 4595), (7392, 2244), (3484, 2829), (6271, 2135),
    (4985, 140), (1916, 1569), (7280, 4899), (7509, 3239), (10, 2676),
    (6807, 2993), (5185, 3258), (3023, 1942),
]

# Rota ótima oficial (TSPLIB att48.opt.tour), convertida da numeração de nós
# 1-based do arquivo original para índices 0-based (compatíveis com ATT48_COORDS).
ATT48_OPTIMAL_TOUR: List[int] = [i - 1 for i in [
    1, 8, 38, 31, 44, 18, 7, 28, 6, 37, 19, 27, 17, 43, 30, 36, 46, 33, 20,
    47, 21, 32, 39, 48, 5, 42, 24, 10, 45, 35, 4, 26, 2, 29, 34, 41, 16, 22,
    3, 23, 14, 25, 13, 11, 12, 15, 40, 9,
]]

ATT48_OPTIMAL_LENGTH: float = 10628  # ótimo publicado pela TSPLIB (distância ATT)


def att_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """
    Distância "ATT" pseudo-euclidiana oficial da TSPLIB -- usada
    especificamente para os benchmarks att48 e att532. NÃO é distância
    euclidiana comum: ela divide a diferença ao quadrado por 10 antes da
    raiz quadrada, depois arredonda pro inteiro mais próximo e soma 1 ao
    resultado se esse arredondamento ficou abaixo do valor real. Usar
    distância euclidiana comum aqui é o motivo mais frequente pelo qual os
    números de um solver não batem com o ótimo publicado pela TSPLIB.
    """
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    r = ((dx * dx + dy * dy) / 10.0) ** 0.5
    t = int(r + 0.5)  # nint: arredonda pro inteiro mais próximo
    return float(t + 1 if t < r else t)


def build_distance_matrix(coords: List[Tuple[float, float]]) -> np.ndarray:
    """
    Pré-computa a matriz n x n de distâncias ATT entre todos os pares de
    cidades, uma única vez, vetorizada com numpy. Esse é o principal ganho
    de velocidade em relação a recalcular sqrt() para cada aresta em cada
    avaliação de fitness: o fitness passa a ser buscas em array mais uma soma.
    """
    coords_arr = np.asarray(coords, dtype=np.float64)
    diff = coords_arr[:, None, :] - coords_arr[None, :, :]
    r = np.sqrt((diff ** 2).sum(axis=2) / 10.0)
    t = np.floor(r + 0.5)
    return np.where(t < r, t + 1, t)


class TSPSolver:
    """
    Algoritmo genético + busca local 2-opt/Or-opt + perturbação
    double-bridge para o Problema do Caixeiro-Viajante.

    Uma rota é um array numpy de índices de cidade (uma permutação de
    range(n_cidades)); a matriz de distâncias é consultada por índice, então
    nenhuma conta com coordenadas acontece durante o laço de busca em si.
    """

    def __init__(
        self,
        coords: List[Tuple[float, float]],
        distance_matrix: Optional[np.ndarray] = None,
        population_size: int = 100,
        mutation_probability: float = 0.5,
        tournament_size: int = 5,
        immigrant_fraction: float = 0.10,
        n_nearest_neighbor_seeds: int = 10,
        two_opt_every: int = 15,
        stagnation_limit: int = 80,
    ):
        self.coords = coords
        self.n = len(coords)
        self.distance_matrix = (
            distance_matrix if distance_matrix is not None else build_distance_matrix(coords)
        )
        self.population_size = population_size
        self.mutation_probability = mutation_probability
        self.tournament_size = tournament_size
        self.immigrant_fraction = immigrant_fraction
        self.n_nearest_neighbor_seeds = n_nearest_neighbor_seeds
        self.two_opt_every = two_opt_every
        self.stagnation_limit = stagnation_limit

        self.population = self._generate_seeded_population()
        self.best_route: Optional[np.ndarray] = None
        self.best_fitness = float("inf")
        self.fitness_history: List[float] = []
        self.diversity_history: List[float] = []
        self._generations_since_improvement = 0

    # ------------------------------------------------------------------
    # Fitness (buscas na matriz de distâncias, sem conta com coordenadas)
    # ------------------------------------------------------------------
    def fitness(self, route: np.ndarray) -> float:
        """Distância total de uma única rota fechada, via buscas na matriz."""
        shifted = np.roll(route, -1)
        return float(self.distance_matrix[route, shifted].sum())

    def population_fitness(self, population: np.ndarray) -> np.ndarray:
        """Fitness de todas as rotas da população de uma vez (vetorizado)."""
        shifted = np.roll(population, -1, axis=1)
        return self.distance_matrix[population, shifted].sum(axis=1)

    def gap_to_optimal(self, optimal_length: float) -> float:
        """Percentual acima do ótimo conhecido, para a melhor rota encontrada até agora."""
        if self.best_fitness == float("inf"):
            return float("inf")
        return 100.0 * (self.best_fitness - optimal_length) / optimal_length

    # ------------------------------------------------------------------
    # Construção da população
    # ------------------------------------------------------------------
    def _nearest_neighbor_route(self, start: int) -> np.ndarray:
        """
        Constrói uma rota pela heurística do Vizinho Mais Próximo: começa em
        `start` e sempre pula pra cidade mais próxima ainda não visitada.
        Usa a matriz de distâncias, então essa busca é só índices e mínimos.
        """
        n = self.n
        visited = np.zeros(n, dtype=bool)
        route = np.empty(n, dtype=int)
        route[0] = start
        visited[start] = True
        current = start
        for i in range(1, n):
            dists = self.distance_matrix[current].copy()
            dists[visited] = np.inf  # nunca escolhe uma cidade já visitada
            nxt = int(np.argmin(dists))
            route[i] = nxt
            visited[nxt] = True
            current = nxt
        return route

    def _generate_seeded_population(self) -> np.ndarray:
        """Mistura algumas rotas do Vizinho Mais Próximo com rotas aleatórias, para diversidade."""
        n_seeds = min(self.n_nearest_neighbor_seeds, self.population_size, self.n)
        starts = random.sample(range(self.n), n_seeds)
        seeded = [self._nearest_neighbor_route(s) for s in starts]
        random_part = [np.random.permutation(self.n) for _ in range(self.population_size - n_seeds)]
        return np.array(seeded + random_part)

    def _inject_immigrants(self, population: np.ndarray) -> np.ndarray:
        """
        Substitui uma fração da população (nunca a elite) por rotas
        totalmente novas e aleatórias. Isso injeta material genético fresco
        a cada geração, combatendo o colapso de diversidade que acontece
        quando a população converge cedo demais para rotas parecidas.
        """
        n_immigrants = int(len(population) * self.immigrant_fraction)
        if n_immigrants == 0:
            return population
        kept = population[:-n_immigrants]
        immigrants = np.array([np.random.permutation(self.n) for _ in range(n_immigrants)])
        return np.concatenate([kept, immigrants])

    def population_diversity(self, population: np.ndarray) -> float:
        """
        Fração de arestas únicas em toda a população (0 a 1; valor baixo
        indica que a população convergiu para rotas quase idênticas). Serve
        pra detectar convergência prematura, que é o principal risco de um
        GA parar de melhorar cedo demais.
        """
        shifted = np.roll(population, -1, axis=1)
        edges = np.stack([np.minimum(population, shifted), np.maximum(population, shifted)], axis=-1)
        flat = edges.reshape(-1, 2)
        unique_edges = len(np.unique(flat, axis=0))
        return unique_edges / flat.shape[0]

    # ------------------------------------------------------------------
    # Operadores genéticos
    # ------------------------------------------------------------------
    def _tournament_selection(self, population: np.ndarray, fitness_values: np.ndarray) -> np.ndarray:
        """
        Seleção por torneio: sorteia `tournament_size` indivíduos aleatórios
        e retorna o melhor entre eles. Menos tendenciosa que a seleção
        proporcional ao fitness (1/fitness), que favorece demais os melhores
        indivíduos assim que a população começa a convergir.
        """
        size = min(self.tournament_size, len(population))
        contenders = random.sample(range(len(population)), size)
        best_idx = min(contenders, key=lambda i: fitness_values[i])
        return population[best_idx]

    def _order_crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> np.ndarray:
        """
        Crossover de ordem (OX): copia um trecho contínuo do pai 1 pro
        filho, e preenche as posições restantes com as cidades do pai 2, na
        ordem em que aparecem, pulando as que já foram copiadas. Garante
        que o filho continue sendo uma permutação válida (visita cada
        cidade exatamente uma vez).
        """
        n = self.n
        start = random.randint(0, n - 1)
        end = random.randint(start + 1, n)

        child = np.full(n, -1, dtype=int)
        child[start:end] = parent1[start:end]
        used = set(parent1[start:end].tolist())

        fill_positions = [i for i in range(n) if i < start or i >= end]
        fill_genes = (gene for gene in parent2.tolist() if gene not in used)
        for pos, gene in zip(fill_positions, fill_genes):
            child[pos] = gene
        return child

    def _mutate_segment_inversion(self, route: np.ndarray) -> np.ndarray:
        """
        Mutação por inversão de segmento: com probabilidade
        `mutation_probability`, inverte um trecho aleatório contínuo da
        rota. Mutação mais forte que simplesmente trocar duas cidades
        vizinhas -- ajuda a escapar de convergência prematura.
        """
        if random.random() >= self.mutation_probability:
            return route
        n = len(route)
        seg_len = random.randint(2, n)
        start = random.randint(0, n - seg_len)
        mutated = route.copy()
        mutated[start:start + seg_len] = mutated[start:start + seg_len][::-1]
        return mutated

    # ------------------------------------------------------------------
    # Busca local
    # ------------------------------------------------------------------
    def _two_opt(self, route: np.ndarray, max_passes: int = 30) -> np.ndarray:
        """
        Busca local 2-opt: procura repetidamente por duas arestas que se
        cruzam no mapa e inverte o trecho entre elas, isso reduz
        a distância total. Roda até convergir de verdade (ou até
        `max_passes` varreduras completas) -- ou seja, até não conseguir
        mais encontrar nenhuma troca que melhore a rota. Só troca a direção
        das arestas; nunca move uma cidade isolada para outro lugar (é
        para isso que existe o Or-opt).
        """
        best = route.copy()
        n = len(best)
        dm = self.distance_matrix
        improved = True
        passes = 0
        while improved and passes < max_passes:
            improved = False
            passes += 1
            for i in range(n - 1):
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue  # inverteria a rota inteira, não muda nada
                    a, b, c, d = best[i], best[i + 1], best[j], best[(j + 1) % n]
                    if dm[a, c] + dm[b, d] < dm[a, b] + dm[c, d]:
                        best[i + 1:j + 1] = best[i + 1:j + 1][::-1]
                        improved = True
        return best

    def _or_opt(self, route: np.ndarray, max_passes: int = 5, segment_lengths: Tuple[int, ...] = (1, 2, 3)) -> np.ndarray:
        """
        Busca local Or-opt: tenta mover segmentos pequenos (de 1, 2 ou 3
        cidades consecutivas) para outra posição da rota, mantendo a troca
        somente se ela encurtar a distância total. Complementa o 2-opt: o
        2-opt nunca consegue relocar uma cidade isolada que ficou "no lugar
        errado" -- só troca a direção de arestas -- e é exatamente essa
        lacuna que o Or-opt cobre.
        """
        best = route.copy()
        n = len(best)
        dm = self.distance_matrix
        improved = True
        passes = 0
        while improved and passes < max_passes:
            improved = False
            passes += 1
            for seg_len in segment_lengths:
                if seg_len >= n:
                    continue
                for i in range(n):
                    seg_indices = [(i + k) % n for k in range(seg_len)]
                    if len(set(seg_indices)) < seg_len:
                        continue  # segmento se sobrepõe a si mesmo (n muito pequeno), pula

                    prev_idx, next_idx = (i - 1) % n, (i + seg_len) % n
                    if prev_idx in seg_indices or next_idx in seg_indices:
                        continue

                    segment = best[seg_indices]
                    a, b, c, d = best[prev_idx], segment[0], segment[-1], best[next_idx]
                    # quanto se ganha ao "arrancar" o segmento do lugar atual
                    removal_gain = dm[a, b] + dm[c, d] - dm[a, d]
                    if removal_gain <= 0:
                        continue  # nem remover o segmento já ajudaria, nem vale tentar reinserir

                    # tenta inserir o segmento entre cada outro par de cidades adjacentes
                    for j in range(n):
                        if j in seg_indices or (j + 1) % n in seg_indices or j == prev_idx:
                            continue
                        p, q = best[j], best[(j + 1) % n]
                        insertion_cost = dm[p, segment[0]] + dm[segment[-1], q] - dm[p, q]
                        if insertion_cost < removal_gain:
                            remaining = np.array([best[k] for k in range(n) if k not in seg_indices])
                            insert_at = int(np.where(remaining == best[j])[0][0]) + 1
                            best = np.concatenate([remaining[:insert_at], segment, remaining[insert_at:]])
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
        return best

    def _double_bridge(self, route: np.ndarray) -> np.ndarray:
        """
        Perturbação "double bridge" (4-opt): corta a rota em 4 segmentos
        consecutivos (A, B, C, D) e reconecta como A, C, B, D.

        Esse movimento é o escape padrão usado em Iterated Local Search
        para TSP. O motivo de ele ser necessário: o 2-opt só troca a
        direção de duas arestas, e o Or-opt só reloca um segmento pequeno
        -- então, uma vez que a rota chega num ponto onde nenhum dos dois
        consegue mais encurtá-la (um "ótimo local"), ela fica presa ali,
        mesmo que exista uma rota genuinamente mais curta por perto no
        espaço de busca. O double bridge muda 4 arestas de uma vez, num
        padrão que nenhuma jogada única de 2-opt ou Or-opt consegue
        desfazer -- então ele realmente empurra a rota para outra região
        do espaço de busca, em vez da busca local simplesmente reencontrar
        o mesmo lugar.
        """
        n = len(route)
        if n < 8:
            return route.copy()  # pequeno demais para cortar em 4 segmentos com sentido
        p1, p2, p3 = sorted(random.sample(range(1, n), 3))
        a, b, c, d = route[:p1], route[p1:p2], route[p2:p3], route[p3:]
        return np.concatenate([a, c, b, d])

    # ------------------------------------------------------------------
    # Laço principal
    # ------------------------------------------------------------------
    def run(self, n_generations: int, callback: Optional[Callable[[int, float, float], None]] = None) -> Tuple[np.ndarray, float]:
        """
        Roda o algoritmo genético por n_generations gerações.
        `callback(generation, best_fitness, diversity)`, se fornecido, é
        chamado uma vez por geração (por exemplo, pra imprimir o progresso
        ou alimentar uma visualização).

        Retorna (melhor_rota, melhor_fitness).
        """
        for generation in range(1, n_generations + 1):
            fitness_values = self.population_fitness(self.population)
            order = np.argsort(fitness_values)
            self.population = self.population[order]
            fitness_values = fitness_values[order]

            # refinamento memético periódico da elite (2-opt seguido de Or-opt)
            if generation % self.two_opt_every == 0:
                improved = self._or_opt(self._two_opt(self.population[0]))
                improved_fitness = self.fitness(improved)
                if improved_fitness < fitness_values[0]:
                    self.population[0] = improved
                    fitness_values[0] = improved_fitness

            best_fitness = fitness_values[0]

            # --- rastreamento de estagnação ---------------------------
            # Uma geração só conta como "melhorou" se o melhor fitness
            # realmente caiu. Enquanto continuar caindo, esse contador fica
            # em 0 e nada abaixo dispara -- o mecanismo de perturbação só
            # ativa quando o progresso genuíno já parou.
            if best_fitness < self.best_fitness - 1e-9:
                self.best_fitness = best_fitness
                self.best_route = self.population[0].copy()
                self._generations_since_improvement = 0
            else:
                self._generations_since_improvement += 1

            # --- mecanismo de escape (Iterated Local Search) ----------
            # Depois que a melhor rota não melhora por `stagnation_limit`
            # gerações seguidas, isso é a assinatura de estar preso num
            # ótimo local de 2-opt/Or-opt: esses dois operadores já
            # espremeram toda melhoria que conseguem encontrar, então
            # nenhuma quantidade extra de crossover/mutação no resto da
            # população deve conseguir superar essa rota também.
            #
            # A correção: perturbar a rota atual com um double bridge (uma
            # mudança que 2-opt/Or-opt não conseguem desfazer de imediato),
            # e então reotimizar essa rota perturbada com 2-opt + Or-opt de
            # novo. Isso é "chutar, depois redescer" -- o padrão clássico
            # de Iterated Local Search.
            #
            # A rota perturbada e reotimizada é instalada como a nova
            # melhor INCONDICIONALMENTE, mesmo que seu fitness fique um
            # pouco pior do que o que tínhamos. Isso é intencional: se só
            # aceitássemos quando estritamente melhor, a busca quase sempre
            # rejeitaria o chute (uma perturbação aleatória raramente cai
            # em algo melhor de primeira) e a próxima geração simplesmente
            # redescobriria o mesmo ótimo local -- travando a busca para
            # sempre. Ao sempre migrar para o novo ponto, as próximas
            # gerações de 2-opt/Or-opt/mutação recebem uma rota de partida
            # genuinamente diferente para refinar, dando à busca uma chance
            # real de achar uma bacia melhor, em vez de orbitar sempre a mesma.
            if self._generations_since_improvement >= self.stagnation_limit:
                perturbed = self._or_opt(self._two_opt(self._double_bridge(self.best_route)))
                perturbed_fitness = self.fitness(perturbed)
                self.population[0] = perturbed
                fitness_values[0] = perturbed_fitness
                self.best_fitness = perturbed_fitness
                self.best_route = perturbed.copy()
                self._generations_since_improvement = 0  # reinicia a contagem para a próxima janela de estagnação

            diversity = self.population_diversity(self.population)
            self.fitness_history.append(best_fitness)
            self.diversity_history.append(diversity)

            if callback:
                callback(generation, best_fitness, diversity)

            # constrói a próxima geração: elitismo + seleção por torneio +
            # crossover de ordem + mutação por inversão de segmento + imigrantes aleatórios
            new_population = [self.population[0]]
            while len(new_population) < self.population_size:
                p1 = self._tournament_selection(self.population, fitness_values)
                p2 = self._tournament_selection(self.population, fitness_values)
                child = self._order_crossover(p1, p2)
                child = self._mutate_segment_inversion(child)
                new_population.append(child)

            self.population = self._inject_immigrants(np.array(new_population))

        return self.best_route, self.best_fitness


if __name__ == "__main__":
    solver = TSPSolver(ATT48_COORDS)

    # estado mutável via closure: guarda o fitness da geração anterior para
    # o callback conseguir saber se ESTA geração realmente melhorou em
    # relação a ela. Uma variável comum não pode ser reatribuída dentro de
    # uma função aninhada sem "nonlocal", então uma lista de um elemento é
    # usada aqui como alternativa mais simples.
    last_fitness = [float("inf")]

    def progress(generation, best_fitness, diversity):
        # só imprime quando a distância desta geração é estritamente menor
        # que a da geração anterior -- ou seja, só em melhoria genuína
        if best_fitness < last_fitness[0] - 1e-9:
            gap = 100 * (best_fitness - ATT48_OPTIMAL_LENGTH) / ATT48_OPTIMAL_LENGTH
            print(f"Geração {generation}: melhor = {best_fitness:.0f} "
                  f"({100 - gap:.2f}% do ótimo) | diversidade = {diversity:.3f}")
        last_fitness[0] = best_fitness

    best_route, best_fitness = solver.run(n_generations=8000, callback=progress)

    print()
    print(f"Ótimo oficial da TSPLIB para att48: {ATT48_OPTIMAL_LENGTH}")
    print(f"Melhor encontrado por este solver:  {best_fitness:.0f}")
    print(f"Gap para o ótimo:                   {solver.gap_to_optimal(ATT48_OPTIMAL_LENGTH):.2f}%")