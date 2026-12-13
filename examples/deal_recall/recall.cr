require "json"
require "../../src/csv"
require "../../src/influence"

# Score a small CRM export offline. Keep the model separate from list filtering.
module DealRecall
  extend self

  DIR      = __DIR__
  RELEASES = {
    "eu"      => {name: "EU data residency", update: "We now offer EU hosting for workspace records and backups."},
    "scim"    => {name: "SCIM provisioning", update: "We now support SCIM user provisioning and deactivation with Okta and Entra ID, including group sync."},
    "exports" => {name: "Scheduled exports", update: "You can now schedule daily, weekly or monthly CSV reports for email delivery."},
  }
  # Demo thresholds only. Tune on independently reviewed notes before a pilot.
  MIN_MARGIN  = 0.40
  MAX_NOVELTY = 0.65

  def read_csv(text : String, columns : Array(String))
    raise ArgumentError.new("Expected UTF-8 CSV") unless text.valid_encoding?
    rows = Semrember::Csv.parse_csv(text)
    raise ArgumentError.new("Expected header #{columns.join(',')} and at least one row") unless rows.size > 1 && rows.shift == columns
    rows.each_with_index(2) do |row, line|
      row.map!(&.strip)
      unless row.size == columns.size && row.none?(&.empty?)
        raise ArgumentError.new("Missing or extra fields on record #{line}")
      end
    end
    rows
  end

  class Scorer
    @indices : Hash(String, Int32)
    @training : Hash(String, String)
    @memory : Semrember::Memory

    def initialize(examples = File.read("#{DIR}/blockers.csv"))
      @training = {} of String => String
      DealRecall.read_csv(examples, %w(example label)).each do |row|
        key, label = row
        raise ArgumentError.new("Duplicate training example") if @training.has_key?(key)
        @training[key] = label
      end
      unless @training.values.uniq.sort == (RELEASES.keys + ["other"]).sort
        raise ArgumentError.new("Provide examples for each release and other")
      end

      @memory = Semrember::Memory.new.fit(@training)
      @indices = @training.keys.each_with_index.to_h
    end

    def classify(note : String)
      first, second = @memory.query(note, 2)
      label, top = first
      denominator = top.abs + second[1].abs
      margin = denominator > 1e-12 ? (top - second[1]) / denominator : 0.0
      novelty = @memory.novelty(note)
      key, cosine = @memory.similar(note, 1).first
      reason = if novelty > MAX_NOVELTY
                 "Unfamiliar note"
               elsif margin < MIN_MARGIN
                 "Ambiguous"
               elsif label == "other"
                 "Other blocker"
               elsif @training[key] != label
                 "Conflicting example"
               end

      # Compare ungated winners with the same vocabulary and one example removed.
      without = @memory.leave_one_out_scores(note, @indices[key])
      alternate = @memory.labels[without.index(without.max).not_nil!]
      {
        label: label, reason: reason, runnerUp: second[0],
        margin: margin.round(4), novelty: novelty.round(4),
        example: key, exampleLabel: @training[key], cosine: cosine.round(4),
        withoutExample: alternate,
      }
    end

    def score(deals : String, synthetic : Bool)
      rows = DealRecall.read_csv(deals, %w(id account owner arr_usd contactable note))
      seen = Set(String).new
      total = 0_i64
      results = rows.compact_map do |row|
        id, account, owner, amount, contactable, note = row
        raise ArgumentError.new("Duplicate opportunity ID") unless seen.add?(id)
        raise ArgumentError.new("contactable must be yes or no") unless {"yes", "no"}.includes?(contactable)
        next if contactable == "no" # Exclude from scoring, both baselines and the HTML.
        arr = amount.to_i64?
        unless arr && arr >= 0 && arr <= 9_007_199_254_740_991_i64 - total
          raise ArgumentError.new("Expected whole USD with a total within JavaScript's safe integer range")
        end
        total += arr
        classify(note).merge({id: id, account: account, owner: owner, arr: arr, note: note})
      end
      {
        synthetic: synthetic, releases: RELEASES, examples: @training.size,
        excluded: rows.size - results.size, minMargin: MIN_MARGIN, maxNovelty: MAX_NOVELTY,
        deals: results.sort_by { |deal| {-deal[:arr], deal[:id]} },
      }
    end
  end

  def snapshot(report)
    # Keep arbitrary CSV text inert even when embedded in a script element.
    "const report = " + report.to_json.gsub('<', "\\u003c") + ";\n"
  end

  def standalone(report)
    File.read("#{DIR}/index.html")
      .sub(%(<link rel="stylesheet" href="app.css">)) { "<style>#{File.read("#{DIR}/app.css")}</style>" }
      .sub(%(<script src="sample.js"></script>)) { "<script>#{snapshot(report)}</script>" }
      .sub(%(<script src="app.js"></script>)) { "<script>#{File.read("#{DIR}/app.js")}</script>" }
  end
end
