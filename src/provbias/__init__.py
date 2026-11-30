"""provbias — pipeline de pesquisa sobre viés de proveniência em detectores de fake news.

Organização (cada subpacote corresponde a uma etapa do pipeline):

- ``provbias.data``      aquisição verificada por hash e construção do corpus canônico
- ``provbias.text``      normalizações e atributos superficiais de texto (documentados e testados)
- ``provbias.audit``     Estudo 0: auditoria (duplicatas, reconciliação, inventário de artefatos)
- ``provbias.splits``    protocolos de avaliação (R, RG, LODO, LOPO, WP, IF, T)
- ``provbias.eval``      métricas de desempenho e de dependência de proveniência, bootstrap, testes
- ``provbias.models``    baselines de proveniência e modelos lineares
- ``provbias.experiments`` Estudos E1+ (executados apenas após o pré-registro)
"""

__version__ = "0.1.0"
