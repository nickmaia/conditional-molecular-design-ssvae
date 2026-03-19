# SSVAE for Molecular Property Prediction and Design

Este projeto implementa um **Semi-Supervised Variational Autoencoder (SSVAE)** para representação de moléculas em formato SMILES, predição de propriedades moleculares e geração de novas estruturas. 

O modelo trabalha com três propriedades-alvo: **ExactMolWt**, **MolLogP** e **QED**, usando pré-processamento de sequências SMILES, codificação one-hot e padronização das propriedades com `StandardScaler`. 

## Estrutura do projeto

- `SSVAE.py`: definição da arquitetura do modelo, incluindo preditor, encoder, decoder, funções objetivo, inferência latente e amostragem molecular. 
- `preprocessing.py`: tokenização de SMILES, padding, one-hot encoding, cálculo de propriedades com RDKit e canonização de SMILES. 
- `run.py`: script de treinamento, validação, avaliação e salvamento do checkpoint `zinc_model.pt`. 
- `inference.py`: script para carregar o modelo treinado e predizer propriedades a partir de uma ou mais SMILES. 
- `app.py`: interface web com Streamlit para predição interativa de propriedades moleculares. 
- `molecule_to_image.py`: utilitário simples para converter uma SMILES em imagem usando RDKit. 
- `requirements.txt`: lista básica de dependências do projeto. 

## Requisitos

Instale as dependências do projeto com:

```bash
pip install -r requirements.txt
```

As dependências listadas incluem `numpy`, `pandas`, `torch`, `torchvision`, `sklearn`, `rdkit` e `tqdm`. 

## Treinamento

O script de treinamento utiliza o arquivo `./data/ZINC_310k.csv` como entrada e salva o modelo treinado em `./zinc_model.pt`. 

Para treinar o modelo, execute:

```bash
python run.py
```

Os principais hiperparâmetros definidos no script incluem `frac = 0.5`, `beta = 100`, `ntrn = 30000`, `frac_val = 0.05`, `ntst = 10`, `dim_z = 100`, `dim_h = 250`, `n_hidden = 3` e `batch_size = 200`. 

Durante o treinamento, o pipeline:
1. lê as moléculas e propriedades do dataset; 
2. converte as SMILES em sequências de índices; 
3. aplica padding e one-hot encoding; 
4. normaliza as propriedades com `StandardScaler`; 
5. treina o SSVAE e salva o checkpoint final. 

## Inferência

Após o treinamento, a inferência pode ser feita com o script:

```bash
python inference.py
```

Esse script carrega `zinc_model.pt`, reconstrói o `StandardScaler` com os parâmetros salvos no checkpoint e prediz `ExactMolWt`, `MolLogP` e `QED` para a SMILES informada. 

O exemplo presente no arquivo usa a molécula:

```text
CC(=O)N1CCN(C(=O)c2ccccc2)CC1
```



## Aplicação web

A interface Streamlit permite digitar uma ou mais SMILES, uma por linha, e obter as propriedades previstas para cada molécula. 

Para executar a aplicação:

```bash
streamlit run app.py
```

A interface mostra os resultados em três métricas: `ExactMolWt`, `MolLogP` e `QED`. 

## Pré-processamento

O vocabulário de tokens SMILES é definido manualmente no projeto e inclui símbolos como `Br`, `Cl`, `Si`, `Sn`, dígitos, sinais de ligação e caracteres estruturais. 

A função `smiles_to_seq()` converte cada string SMILES em uma sequência de índices inteiros, enquanto `vectorize()` transforma essas sequências em tensores one-hot e gera os pares deslocados `Xs` e `X` usados pelo modelo. 

## Arquitetura do modelo

O arquivo `SSVAE.py` define três blocos principais:
- um preditor recorrente baseado em GRU bidirecional para estimar as propriedades; 
- um encoder recorrente que combina entrada molecular e propriedades para obter os parâmetros latentes; 
- um decoder recorrente que reconstrói a sequência SMILES a partir do vetor latente e das propriedades. 

O modelo também implementa predição de propriedades, projeção para o espaço latente, geração não condicional e geração condicional por propriedade. 

## Saídas do projeto

O checkpoint salvo contém:
- pesos do modelo (`state_dict`); 
- dimensões e hiperparâmetros da arquitetura; 
- vocabulário (`char_set`); 
- parâmetros do `StandardScaler`; 
- histórico de treino e validação. 

## Observações

Os scripts `app.py`, `run.py`, `preprocessing.py` e `SSVAE.py` anexados aparentam precisar de revisão de indentação antes da execução direta, já que vários blocos aparecem sem recuo adequado no conteúdo atual. 

Também é necessário garantir que o arquivo `zinc_model.pt` exista no diretório raiz para inferência e uso da aplicação web.