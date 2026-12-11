% =================================== ФАКТЫ =================================== %
% swipl 
% ============== ФАКТЫ С 1 АРГУМЕНТОМ ============== %

% character(X) - предикат, определяющий, что X является игровым персонажем.
character(astarion).
character(gale).
character(wyll).
character(laezel).
character(shadowheart).
character(kharlach).
character(halsin).
character(minsc).
character(jaheira).
character(minthara).

% class(X) - предикат, определяющий, что X является доступным игровым классом.
class(rogue).
class(barbarian).
class(bard).
class(cleric).
class(druid).
class(fighter).
class(monk).
class(paladin).
class(ranger).
class(sorcerer).
class(warlock).
class(wizard).

% race(X) - предикат, определяющий, что X является доступной игровой расой.
race(elf).
race(half_elf).
race(tiefling).
race(drow).
race(human).
race(githyanki).
race(wood_elf).
race(dark_elf).

% ============== ФАКТЫ С 2 И БОЛЕЕ АРГУМЕНТАМИ ============== %

% has_class(Person, Class) - факт связи: персонаж Person имеет игровой класс Class.
has_class(astarion, rogue).
has_class(gale, wizard).
has_class(shadowheart, cleric).
has_class(wyll, warlock).
has_class(halsin, druid).
has_class(jaheira, druid).
has_class(kharlach, barbarian).
has_class(minthara, paladin).
has_class(laezel, fighter).
has_class(minsc, ranger).

% has_race(Person, Race) - факт связи: персонаж Person имеет игровую расу Race.
has_race(astarion, elf).
has_race(minsc, human).
has_race(wyll, human).
has_race(kharlach, tiefling).
has_race(shadowheart, half_elf).
has_race(minthara, dark_elf).
has_race(gale, human).
has_race(halsin, wood_elf).
has_race(laezel, githyanki).
has_race(jaheira, half_elf).

% hates(Person1, Person2) - факт отношения: персонаж Person1 ненавидит персонажа Person2.
hates(shadowheart, laezel).
hates(wyll, kharlach).
hates(minthara, minsc).

% loves(Person1, Person2) - факт отношения: персонаж Person1 любит персонажа Person2.
loves(astarion, wyll).
loves(kharlach, wyll).
loves(laezel, wyll).
loves(jaheira, minsc).

% ability_scores(Person, Str, Dex, Con, Int, Wis, Cha) - комплексный факт.
% Хранит численные значения атрибутов персонажа: Сила, Ловкость, Выносливость, Интеллект, Мудрость, Харизма.
ability_scores(laezel, 17, 13, 15, 10, 12, 8).
ability_scores(astarion, 10, 17, 14, 13, 13, 10).
ability_scores(shadowheart, 13, 13, 14, 10, 17, 10).
ability_scores(wyll, 8, 13, 14, 13, 10, 17).
ability_scores(minthara, 17, 12, 13, 8, 10, 15).
ability_scores(kharlach, 17, 16, 18, 8, 10, 15).



% =================================== ПРАВИЛА =================================== %

% character_details(Person, Race, Class) - правило вывода детальной информации.
character_details(X, Y, Z):-
    has_race(X, Y),
    has_class(X, Z).

% jealous(Person1, Person2) - правило, определяющее любовный треугольник.
% Истинно, если Person1 любит Z, и Person2 любит Z, и Person1 и Person2 — разные люди.
jealous(X, Y):-
    loves(X, Z),
    loves(Y, Z),
    X \= Y.

% is_in_conflict_with(Person1, Person2) - правило наличия конфликта.
% истинно, если первый ненавидит второго ИЛИ второй ненавидит первого.
is_in_conflict_with(X, Y):- hates(X, Y).
is_in_conflict_with(X, Y):- hates(Y, X).

% has_night_vision(Person) - правило наличия ночного зрения.
% истинно, если раса эльф ИЛИ полуэльф ИЛИ темный эльф.
has_night_vision(X):-
    has_race(X, elf);
    has_race(X, half_elf);
    has_race(X, dark_elf).

% is_strong(Person) - правило проверки силы.
% Истинно, если значение Силы (Strength) строго больше 12.
is_strong(X):-
    ability_scores(X, Strength, _, _, _, _, _),
    Strength>12.

% is_smarter_than(Person1, Person2) - правило сравнения характеристик.
% Истинно, если значение Интеллекта (Int1) первого персонажа
% строго больше значения Интеллекта (Int2) второго персонажа.
is_smarter_than(X, Y):-
    ability_scores(X, _, _, _, Int1, _, _),
    ability_scores(Y, _, _, _, Int2, _, _),
    Int1 > Int2.
