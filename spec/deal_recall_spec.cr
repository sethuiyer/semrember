require "spec"
require "../examples/deal_recall/recall"

private def recall_rows(*rows : String)
  "id,account,owner,arr_usd,contactable,note\n" + rows.join("\n")
end

describe DealRecall::Scorer do
  it "reproduces the checked-in browser demo with an independent list of opportunities" do
    input = File.read("#{DealRecall::DIR}/deals.csv")
    report = DealRecall::Scorer.new.score(input, synthetic: true)
    snapshot = File.read("#{DealRecall::DIR}/sample.js")
    JSON.parse(snapshot.lchop("const report = ").strip.rchop(";")).should eq JSON.parse(report.to_json)
    report[:excluded].should eq 2
    report[:deals].size.should eq 18
    examples = Semrember::Csv.load_pairs("#{DealRecall::DIR}/blockers.csv", "example", "label").to_h
    report[:deals].each { |d| examples.has_key?(d[:note]).should be_false }
    eu = report[:deals].select { |d| d[:label] == "eu" && !d[:reason] }
    eu.map(&.[:arr]).should eq [126000, 84000, 72000, 58000, 42000]
    literal = report[:deals].select { |d| d[:note].downcase.includes?("eu data residency") }
    literal.map(&.[:id]).should eq ["D-1048"]
    report[:deals].find! { |d| d[:id] == "D-1102" }[:reason].should eq "Ambiguous"
    report[:deals].find! { |d| d[:id] == "D-1107" }[:reason].should eq "Unfamiliar note"
    report[:deals].find! { |d| d[:id] == "D-1106" }[:reason].should eq "Other blocker"
  end

  it "computes the alternate label from a real deletion counterfactual" do
    note = "IT cannot manage manual onboarding and offboarding for 800 seats."
    result = DealRecall::Scorer.new.classify(note)
    training = Semrember::Csv.load_pairs("#{DealRecall::DIR}/blockers.csv", "example", "label").to_h
    memory = Semrember::Memory.new.fit(training)
    memory.delete(result[:example])
    result[:label].should eq "scim"
    result[:withoutExample].should_not eq result[:label]
    result[:withoutExample].should eq memory.query(note).first[0]
  end

  it "excludes suppressed notes before either comparison and escapes script boundaries" do
    csv = recall_rows("1,Hidden,Pat,999999,no,private phrase",
      %(2,Visible,Lee,25000,yes,"EU data residency, </script><script>alert(1)</script>"))
    report = DealRecall::Scorer.new.score(csv, synthetic: false)
    report[:deals].size.should eq 1
    report[:synthetic].should be_false
    html = DealRecall.standalone(report)
    html.should_not contain("private phrase")
    html.should_not contain("999999")
    html.should_not contain("<script>alert(1)")
    html.should contain("\\u003c/script>")
    html.should_not contain(%(src="sample.js"))
    html.should_not contain(%(src="app.js"))
    html.should_not contain(%(href="app.css"))
  end

  it "handles a fully suppressed list and rejects inputs that could inflate pipeline" do
    scorer = DealRecall::Scorer.new
    row = "1,Firm,Rep,800,no,No budget"
    scorer.score(recall_rows(row), false)[:deals].should be_empty
    expect_raises(ArgumentError) { scorer.score(recall_rows(row, row), false) }
    ["", "yes,other", "maybe"].each do |flag|
      expect_raises(ArgumentError) { scorer.score(recall_rows("2,Co,Pat,8,#{flag},Note"), false) }
    end
    ["-1", "1.25", "12k", "9007199254740992"].each do |amount|
      expect_raises(ArgumentError) { scorer.score(recall_rows("2,Co,Pat,#{amount},yes,Note"), false) }
    end
  end
end
