# Probest: projeto de Probabilidade e Estatística (M-Lab NDT)

Código do projeto do curso COE241. Faz a análise exploratória, a estimação por máxima verossimilhança, a inferência Bayesiana com priors conjugadas e os testes de razão de verossimilhança, usando medições de desempenho de rede do M-Lab NDT.

## Arquivos

- `analise.py`: script que faz toda a análise.
- `ndt_tests_corrigido.csv`: dados usados.
- `requirements.txt`: bibliotecas Python necessárias.

## Como rodar

```bash
pip install -r requirements.txt
python analise.py
```

O script lê o CSV na mesma pasta e cria as pastas `figs/` (gráficos) e `tex/` (tabelas e resultados em JSON).

## O que o script faz

1. Remove as linhas com valores negativos e converte as unidades (throughput em Mbps, RTT em ms).
2. Calcula as estatísticas descritivas por cliente e por servidor e gera histogramas, boxplots e gráficos de dispersão para o `client05` e o `client12`.
3. Ajusta por máxima verossimilhança um modelo Gama (throughput), Normal (RTT) e Binomial (perda de pacotes).
4. Faz a inferência Bayesiana com os pares Gama-Gama, Normal-Normal e Beta-Binomial, com divisão 70% treino e 30% teste (semente 2026), e compara a preditiva com os dados de teste.
5. Aplica dois testes de razão de verossimilhança entre o `client05` e o `client12`, um para throughput e outro para RTT.

## Autor

Cristian Andrade 
