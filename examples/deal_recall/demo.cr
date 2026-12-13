require "./recall"

# Only the bundled synthetic data can be used to regenerate the tracked snapshot.
sample = ARGV == ["--sample"]
abort "Usage: demo [deals.csv | --sample]" if ARGV.size > 1
begin
  synthetic = sample || ARGV.empty?
  deals = synthetic ? "#{__DIR__}/deals.csv" : ARGV.first
  report = DealRecall::Scorer.new.score(File.read(deals), synthetic)
  print sample ? DealRecall.snapshot(report) : DealRecall.standalone(report)
rescue ex : ArgumentError | File::Error
  abort "Deal Recall: #{ex.message}"
end
