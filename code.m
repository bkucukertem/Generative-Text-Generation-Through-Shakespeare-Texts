datafile = fileread('train.txt','Encoding','UTF-8');
numbers = string(0:9);
speakernames = unique(strip(extractBetween(datafile,'.',':')));

datastore = tabularTextDatastore(datafile,...
    'Delimiter','\n','ReadVariableNames',false, 'TextType','string');
datastore.ReadSize = 1e4; % 10,000 rows ~~ 3MB

fid = fopen("train_clean.txt","w","n","UTF-8");
while hasdata(datastore)
    tabular = read(datastore);              % Var1 sütunu
    lines = lower(tabular.Var1);
    lines = erasePunctuation(lines);

    lines_tokenized = tokenizedDocument(lines);
    lines_tokenized = removeWords(lines_tokenized, speakernames);
    lines_tokenized = removeStopWords(lines_tokenized);
    lines_tokenized = removeWords(lines_tokenized,nums);
    cleaned = join(joinWords(lines_tokenized)," ");
    fprintf(fid,"%s\n", cleaned);
end
endfclose(fid);
reset(datastore);





embeddedwords = trainWordEmbedding("train_clean.txt", ...
    "Dimension", 300, ...
    "Window",    5, ...
    "MinCount",  3, ...
    "NumEpochs", 10);
vectorized_vocabulary = embeddedwords.Vocabulary;
vocabularysize        = numel(vectorized_vocabulary);


cleanLines        = splitlines(fileread("train_clean.txt","Encoding","UTF-8"));
traintextdata_tzd = tokenizedDocument(cleanLines);

enc     = wordEncoding(vectorized_vocabulary);
seqCell = doc2sequence(enc, traintextdata_tzd, "PaddingDirection","none");
seqCell = seqCell(cellfun(@numel, seqCell) > 1);

train_x = cellfun(@(s)s(1:end-1), seqCell, "UniformOutput",false);
train_y = cellfun(@(s)categorical(s(2:end)), seqCell, "UniformOutput",false);
train_x = cellfun(@(v)reshape(v,1,[]), train_x, "UniformOutput",false);
train_y = cellfun(@(c)reshape(c,1,[]), train_y, "UniformOutput",false);
train_x = train_x(:);  train_y = train_y(:);


W0 = word2vec(embeddedwords, vectorized_vocabulary)';   % 300×V ✔

layers = [
    sequenceInputLayer(1,"Name","input")
    wordEmbeddingLayer(300,vocabularysize,"Weights",W0,"Name","embed")
    lstmLayer(512,"OutputMode","sequence","Name","lstm1")
    layerNormalizationLayer("Name","ln1")
    dropoutLayer(0.3)
    lstmLayer(512,"OutputMode","sequence","Name","lstm2")
    layerNormalizationLayer("Name","ln2")
    lstmLayer(512,"OutputMode","sequence","Name","lstm3")
    layerNormalizationLayer("Name","ln3")
    lstmLayer(512,"OutputMode","sequence","Name","lstm4")
    layerNormalizationLayer("Name","ln4")
    fullyConnectedLayer(vocabularysize,"Name","fc")
    softmaxLayer
    classificationLayer];

opts = trainingOptions("adam", ...
    "InitialLearnRate",    4e-3, ...
    "LearnRateSchedule",   "piecewise", ...
    "GradientThreshold",   1, ...
    "SequenceLength",      150, ...
    "MiniBatchSize",       32, ...
    "MaxEpochs",           12, ..., ...
    "Plots",               "training-progress", ...
    "Verbose",             true);

lstmtrain = trainNetwork(train_x, train_y, layers, opts);
finalLoss  = lstmtrain.TrainingHistory.Loss(end);
perplexity = exp(finalLoss);
fprintf("LSTM perplexity ≈ %.1f\n", perplexity);

