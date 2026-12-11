% === ПРОСТЫЕ ЗАПРОСЫ К БАЗЕ ЗНАНИЙ (Поиск фактов) === %

has_race(shadowheart, dark_elf). % Результат: false.
has_race(astarion, elf). % Результат: true.
has_race(minsc, human). % Результат: true.

has_class(minthara, paladin). % Результат: true.
has_class(shadowheart, warlock). % Результат: false.
has_class(wyll, warlock). % Результат: true.

% === ЗАПРОСЫ С ПЕРЕМЕННЫМИ (Поиск объектов с характеристиками) === %

% Какая раса у Астариона?
has_race(astarion, Race). % Результат: elf.

% Кто из персонажей является человеком?
has_race(Who, human). % Результат: minsc; wyll; gale.

% === ЗАПРОСЫ С ЛОГИЧЕСКИМИ ОПЕРАТОРАМИ (И, ИЛИ, НЕ) === %

% [AND] Кто является человеком И его любит Джахейра?
has_race(Who, human), loves(jaheira, Who). % Результат: minsc.

% [AND] С кем у Уилла взаимная любовь?
loves(wyll, Who), loves(Who, wyll). % Результат: false.

% [OR] Кто может колдовать? 
has_class(Who, wizard) ; has_class(Who, warlock) ; has_class(Who, sorcerer).
% Результат: gale; wyll


% [NOT] Кто из персонажей человек, но НЕ Минск?
has_race(Who, human), \+ Who=minsc.
% Результат: wyll; gale.

% У кого Харизма больше 11?
ability_scores(Who, _, _, _, _, _, Cha), Cha > 11.
% Результат: wyll; minthara.

% === ЗАПРОСЫ, ТРЕБУЮЩИЕ ВЫПОЛНЕНИЯ ПРАВИЛ === %

% Кто к кому ревнует?
jealous(X, Y). 

% Кто умнее Лаэзель?
is_smarter_than(Who, laezel).

