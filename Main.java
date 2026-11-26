import java.io.File;
import java.io.FileWriter;
import java.io.PrintWriter;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Random;

/**
 * Explainable AI for Cyber Threat Prioritization
 * Java 17/21; no external libraries required.
 * Uses synthetic data for an academic demonstration only.
 */
public class Main {
    private static final int TOTAL_RECORDS = 2500;
    private static final int FEATURE_COUNT = 6;
    private static final Random RANDOM = new Random(42);
    private static final String[] ATTACK_VECTORS = {
        "Network", "Adjacent", "Local", "Physical"
    };
    private static final String[] FEATURE_NAMES = {
        "CVSS score", "EPSS score", "Asset criticality",
        "Exposure score", "Intelligence confidence",
        "Days since disclosure"
    };

    static class Threat {
        int id;
        double cvss, epss, criticality, exposure, confidence, days;
        String attackVector;
        int exploited;
        double predictedProbability, organizationalRisk;
        String priority;

        double[] features() {
            return new double[] {
                cvss / 10.0, epss, criticality / 5.0,
                exposure, confidence, days / 1500.0
            };
        }
    }

    static class LogisticRegressionModel {
        final double[] weights = new double[FEATURE_COUNT];
        double bias;

        private double sigmoid(double value) {
            if (value < -35) return 0.0;
            if (value > 35) return 1.0;
            return 1.0 / (1.0 + Math.exp(-value));
        }

        double predictProbability(double[] features) {
            double z = bias;
            for (int i = 0; i < FEATURE_COUNT; i++) {
                z += weights[i] * features[i];
            }
            return sigmoid(z);
        }

        void train(List<Threat> trainingData, int epochs, double learningRate) {
            for (int epoch = 0; epoch < epochs; epoch++) {
                double[] gradient = new double[FEATURE_COUNT];
                double biasGradient = 0.0;

                for (Threat threat : trainingData) {
                    double[] x = threat.features();
                    double error = predictProbability(x) - threat.exploited;
                    for (int j = 0; j < FEATURE_COUNT; j++) {
                        gradient[j] += error * x[j];
                    }
                    biasGradient += error;
                }

                double count = trainingData.size();
                for (int j = 0; j < FEATURE_COUNT; j++) {
                    weights[j] -= learningRate * gradient[j] / count;
                }
                bias -= learningRate * biasGradient / count;
            }
        }
    }

    private static List<Threat> generateDataset() {
        List<Threat> data = new ArrayList<>();
        for (int i = 1; i <= TOTAL_RECORDS; i++) {
            Threat t = new Threat();
            t.id = i;
            t.cvss = 0.1 + RANDOM.nextDouble() * 9.9;
            t.epss = RANDOM.nextDouble();
            t.criticality = 1 + RANDOM.nextInt(5);
            t.exposure = RANDOM.nextDouble();
            t.confidence = 0.2 + RANDOM.nextDouble() * 0.8;
            t.days = RANDOM.nextInt(1500);
            t.attackVector = ATTACK_VECTORS[RANDOM.nextInt(ATTACK_VECTORS.length)];

            double vectorEffect;
            switch (t.attackVector) {
                case "Network": vectorEffect = 0.9; break;
                case "Adjacent": vectorEffect = 0.35; break;
                case "Physical": vectorEffect = -0.5; break;
                default: vectorEffect = 0.0;
            }

            double logit = -3.1
                + 0.22 * (t.cvss - 5.0)
                + 3.8 * (t.epss - 0.2)
                + 0.55 * t.exposure
                + 0.35 * vectorEffect
                + 0.25 * t.confidence
                - 0.001 * t.days;
            double probability = 1.0 / (1.0 + Math.exp(-logit));
            t.exploited = RANDOM.nextDouble() < probability ? 1 : 0;
            data.add(t);
        }
        return data;
    }

    private static double cvssBaseline(Threat t) {
        return t.cvss / 10.0;
    }

    private static double weightedRiskBaseline(Threat t) {
        return 0.25 * (t.cvss / 10.0)
            + 0.25 * t.epss
            + 0.20 * (t.criticality / 5.0)
            + 0.15 * t.exposure
            + 0.15 * t.confidence;
    }

    private static double rocAuc(int[] actual, double[] scores) {
        int positives = 0;
        int negatives = 0;
        Integer[] order = new Integer[scores.length];
        for (int i = 0; i < scores.length; i++) {
            order[i] = i;
            if (actual[i] == 1) positives++;
            else negatives++;
        }
        if (positives == 0 || negatives == 0) return 0.0;

        java.util.Arrays.sort(order, Comparator.comparingDouble(i -> scores[i]));
        double rankSum = 0.0;
        int start = 0;
        while (start < order.length) {
            int end = start;
            while (end + 1 < order.length
                    && Double.compare(scores[order[end]], scores[order[end + 1]]) == 0) {
                end++;
            }
            double averageRank = ((start + 1) + (end + 1)) / 2.0;
            for (int k = start; k <= end; k++) {
                if (actual[order[k]] == 1) rankSum += averageRank;
            }
            start = end + 1;
        }
        return (rankSum - positives * (positives + 1) / 2.0)
            / (positives * (double) negatives);
    }

    private static double averagePrecision(int[] actual, double[] scores) {
        Integer[] order = new Integer[scores.length];
        int positives = 0;
        for (int i = 0; i < scores.length; i++) {
            order[i] = i;
            if (actual[i] == 1) positives++;
        }
        if (positives == 0) return 0.0;
        java.util.Arrays.sort(order, (a, b) -> Double.compare(scores[b], scores[a]));
        int truePositives = 0;
        double precisionSum = 0.0;
        for (int rank = 0; rank < order.length; rank++) {
            if (actual[order[rank]] == 1) {
                truePositives++;
                precisionSum += truePositives / (double) (rank + 1);
            }
        }
        return precisionSum / positives;
    }

    private static double brierScore(int[] actual, double[] scores) {
        double sum = 0.0;
        for (int i = 0; i < actual.length; i++) {
            double difference = scores[i] - actual[i];
            sum += difference * difference;
        }
        return sum / actual.length;
    }

    private static double precisionAtK(int[] actual, double[] scores, int k) {
        Integer[] order = new Integer[scores.length];
        for (int i = 0; i < scores.length; i++) order[i] = i;
        java.util.Arrays.sort(order, (a, b) -> Double.compare(scores[b], scores[a]));
        k = Math.min(k, scores.length);
        if (k == 0) return 0.0;
        int relevant = 0;
        for (int i = 0; i < k; i++) {
            if (actual[order[i]] == 1) relevant++;
        }
        return relevant / (double) k;
    }

    private static double ndcgAtK(int[] actual, double[] scores, int k) {
        Integer[] order = new Integer[scores.length];
        int positives = 0;
        for (int i = 0; i < scores.length; i++) {
            order[i] = i;
            if (actual[i] == 1) positives++;
        }
        java.util.Arrays.sort(order, (a, b) -> Double.compare(scores[b], scores[a]));
        k = Math.min(k, scores.length);
        double dcg = 0.0;
        for (int i = 0; i < k; i++) {
            dcg += actual[order[i]] / (Math.log(i + 2) / Math.log(2));
        }
        double idealDcg = 0.0;
        for (int i = 0; i < Math.min(k, positives); i++) {
            idealDcg += 1.0 / (Math.log(i + 2) / Math.log(2));
        }
        return idealDcg == 0.0 ? 0.0 : dcg / idealDcg;
    }

    private static void explainThreat(Threat t, LogisticRegressionModel model) {
        double[] x = t.features();
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < FEATURE_COUNT; i++) order.add(i);
        order.sort((a, b) -> Double.compare(
            Math.abs(model.weights[b] * x[b]),
            Math.abs(model.weights[a] * x[a])));

        System.out.println("\nEXPLANATION FOR SYNTHETIC THREAT " + t.id);
        System.out.printf(Locale.US, "Predicted exploitation probability: %.4f%n",
            t.predictedProbability);
        System.out.println("Largest feature contributions in this model:");
        for (int i = 0; i < 3; i++) {
            int feature = order.get(i);
            System.out.printf(Locale.US, "  %s: %.4f%n",
                FEATURE_NAMES[feature], model.weights[feature] * x[feature]);
        }
        System.out.println("These are model contributions, not causal explanations.");
    }

    private static void printCalibration(int[] actual, double[] scores) {
        System.out.println("\nCALIBRATION (10 probability bins)");
        for (int bin = 0; bin < 10; bin++) {
            double lower = bin / 10.0;
            double upper = (bin + 1) / 10.0;
            double probabilitySum = 0.0;
            int positiveSum = 0;
            int count = 0;
            for (int i = 0; i < scores.length; i++) {
                boolean inBin = scores[i] >= lower
                    && (bin == 9 ? scores[i] <= upper : scores[i] < upper);
                if (inBin) {
                    probabilitySum += scores[i];
                    positiveSum += actual[i];
                    count++;
                }
            }
            if (count > 0) {
                System.out.printf(Locale.US,
                    "%.1f-%.1f: predicted=%.3f, observed=%.3f, n=%d%n",
                    lower, upper, probabilitySum / count,
                    positiveSum / (double) count, count);
            }
        }
    }

    private static void saveCsv(List<Threat> ranked) throws Exception {
        File outputDirectory = new File("cyber_threat_outputs");
        if (!outputDirectory.exists() && !outputDirectory.mkdirs()) {
            throw new Exception("Could not create output directory.");
        }
        File outputFile = new File(outputDirectory, "prioritized_threats.csv");
        try (PrintWriter writer = new PrintWriter(new FileWriter(outputFile))) {
            writer.println("ID,CVSS,EPSS,Criticality,Exposure,AttackVector,"
                + "ExploitationProbability,OrganizationalRisk,Priority");
            for (Threat t : ranked) {
                writer.printf(Locale.US,
                    "%d,%.2f,%.4f,%.0f,%.4f,%s,%.4f,%.4f,%s%n",
                    t.id, t.cvss, t.epss, t.criticality, t.exposure,
                    t.attackVector, t.predictedProbability,
                    t.organizationalRisk, t.priority);
            }
        }
        System.out.println("\nCSV report saved to: " + outputFile.getAbsolutePath());
    }

    public static void main(String[] args) {
        try {
            System.out.println("====================================================");
            System.out.println("EXPLAINABLE AI FOR CYBER THREAT PRIORITIZATION");
            System.out.println("====================================================");
            System.out.println("Generating synthetic academic dataset...");

            List<Threat> allData = generateDataset();
            int split = (int) (allData.size() * 0.80);
            List<Threat> trainingData = new ArrayList<>(allData.subList(0, split));
            List<Threat> testingData = new ArrayList<>(allData.subList(split, allData.size()));

            System.out.println("Dataset generated: " + allData.size() + " records");
            System.out.println("Training records: " + trainingData.size());
            System.out.println("Testing records: " + testingData.size());

            LogisticRegressionModel model = new LogisticRegressionModel();
            model.train(trainingData, 3000, 0.15);

            int n = testingData.size();
            int[] actual = new int[n];
            double[] predictions = new double[n];
            double[] cvssScores = new double[n];
            double[] weightedScores = new double[n];

            for (int i = 0; i < n; i++) {
                Threat t = testingData.get(i);
                actual[i] = t.exploited;
                predictions[i] = model.predictProbability(t.features());
                cvssScores[i] = cvssBaseline(t);
                weightedScores[i] = weightedRiskBaseline(t);
                t.predictedProbability = predictions[i];
                t.organizationalRisk = predictions[i]
                    * (t.criticality / 5.0)
                    * (0.5 + 0.5 * t.exposure);

                if (t.organizationalRisk >= 0.35) t.priority = "HIGH";
                else if (t.organizationalRisk >= 0.15) t.priority = "MEDIUM";
                else t.priority = "LOW";
            }

            System.out.println("\nMODEL EVALUATION");
            System.out.printf(Locale.US, "Logistic Regression ROC-AUC: %.4f%n",
                rocAuc(actual, predictions));
            System.out.printf(Locale.US, "Logistic Regression PR-AUC: %.4f%n",
                averagePrecision(actual, predictions));
            System.out.printf(Locale.US, "Brier Score: %.4f%n",
                brierScore(actual, predictions));
            System.out.printf(Locale.US, "Precision@50: %.4f%n",
                precisionAtK(actual, predictions, 50));
            System.out.printf(Locale.US, "NDCG@50: %.4f%n",
                ndcgAtK(actual, predictions, 50));

            System.out.println("\nBASELINE COMPARISON");
            System.out.printf(Locale.US, "CVSS-only ROC-AUC: %.4f%n",
                rocAuc(actual, cvssScores));
            System.out.printf(Locale.US, "Weighted-risk ROC-AUC: %.4f%n",
                rocAuc(actual, weightedScores));

            printCalibration(actual, predictions);

            List<Threat> ranked = new ArrayList<>(testingData);
            ranked.sort(Comparator.comparingDouble(
                (Threat t) -> t.organizationalRisk).reversed());

            System.out.println("\nTOP 10 PRIORITIZED THREATS");
            System.out.printf("%-12s %-7s %-7s %-13s %-12s %-9s%n",
                "Threat ID", "CVSS", "EPSS", "Exploit Prob.", "Risk Score", "Priority");
            for (int i = 0; i < Math.min(10, ranked.size()); i++) {
                Threat t = ranked.get(i);
                System.out.printf(Locale.US,
                    "SYN-%-7d %-7.2f %-7.3f %-13.4f %-12.4f %-9s%n",
                    t.id, t.cvss, t.epss, t.predictedProbability,
                    t.organizationalRisk, t.priority);
            }

            if (!ranked.isEmpty()) explainThreat(ranked.get(0), model);

            double stabilityTotal = 0.0;
            int stabilityCount = Math.min(200, testingData.size());
            for (int i = 0; i < stabilityCount; i++) {
                Threat t = testingData.get(i);
                double before = model.predictProbability(t.features());
                double[] changedFeatures = t.features();
                changedFeatures[0] = Math.min(1.0, changedFeatures[0] + 0.001);
                double after = model.predictProbability(changedFeatures);
                stabilityTotal += Math.abs(after - before);
            }
            System.out.printf(Locale.US,
                "\nMean prediction change after small input perturbation: %.6f%n",
                stabilityTotal / stabilityCount);

            saveCsv(ranked);
            System.out.println("\nProject completed successfully.");
            System.out.println("Note: This is a synthetic academic demonstration, not a live threat feed.");
        } catch (Exception e) {
            System.out.println("Project error: " + e.getMessage());
            e.printStackTrace();
        }
    }
}