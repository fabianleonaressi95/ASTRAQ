% SciPost LaTeX class file
% Simplified version for submission purposes
% Based on SciPost LaTeX template requirements

\ProvidesClass{SciPost}[2024/01/01 SciPost Class]

\LoadClass[11pt,a4paper]{article}

% Required packages
\RequirePackage{amsmath,amssymb,amsthm}
\RequirePackage{graphicx}
\RequirePackage{hyperref}
\RequirePackage{geometry}
\RequirePackage{setspace}
\RequirePackage{booktabs}
\RequirePackage{array}
\RequirePackage{lineno}

% Page layout
\geometry{
  a4paper,
  top=2.5cm,
  bottom=2.5cm,
  left=2.5cm,
  right=2.5cm
}

% Line spacing
\onehalfspacing

% Hyperref setup
\hypersetup{
  colorlinks=true,
  linkcolor=blue,
  citecolor=blue,
  urlcolor=blue,
  pdfpagemode=UseNone
}

% Section formatting
\setcounter{secnumdepth}{3}
\setcounter{tocdepth}{3}

% Section headings
\renewcommand{\section}{\startsection{\section}{1}{0mm}%
  {-\baselineskip}%
  {0.5\baselineskip}%
  {\bfseries\Large\raggedright}}
\renewcommand{\subsection}{\startsection{\subsection}{2}{0mm}%
  {-\baselineskip}%
  {0.3\baselineskip}%
  {\bfseries\large\raggedright}}
\renewcommand{\subsubsection}{\startsection{\subsubsection}{3}{0mm}%
  {-\baselineskip}%
  {0.2\baselineskip}%
  {\bfseries\normalsize\raggedright}}

% Affiliation command
\newcommand{\affiliation}[1]{\gdef\@affiliation{#1}}
\affiliation{Unknown Institution}

% Author command with footnote
\newcommand{\author}[1]{\gdef\@author{#1}}
\author{Unknown Author}

% Title command
\newcommand{\title}[1]{\gdef\@title{#1}}
\title{Untitled}

% Abstract formatting
\renewenvironment{abstract}
{\begin{center}\bfseries\small}
{\end{center}}

% Math operators
\DeclareMathOperator{\Tr}{Tr}
\DeclareMathOperator{\det}{det}
\DeclareMathOperator{\sup}{sup}
\DeclareMathOperator{\inf}{inf}
\DeclareMathOperator{\limsup}{lim sup}
\DeclareMathOperator{\liminf}{lim inf}

% Bold math for vectors
\renewcommand{\vec}[1]{\mathbf{#1}}

% Table formatting
\renewcommand{\arraystretch}{1.2}

% Float placement
\renewcommand{\textfraction}{0.1}
\renewcommand{\topfraction}{0.9}
\renewcommand{\bottomfraction}{0.8}

% Equation numbering
\numberwithin{equation}{section}

% Bibliography style stub
\newcommand{\bibliographystyle}[1]{}
\newcommand{\bibliography}[1]{%
  \begin{thebibliography}{99}
  \bibitem{example} Example reference
  \end{thebibliography}
}

% End of class file